"""
voice_commands.py — Commandes vocales pour contrôler Vision Assistant.

Commandes reconnues (en français) :
  "lire texte"       → lance OCR immédiat
  "décrire scène"    → description complète
  "traduire"         → active/désactive la traduction
  "guidage"          → active/désactive le guidage
  "urgence"          → bouton d'urgence
  "aller à [lieu]"   → navigation vers un lieu
  "sauvegarder"      → sauvegarde la position actuelle
  "plus rapide"      → augmente la vitesse TTS
  "plus lent"        → réduit la vitesse TTS
  "arrêter"          → arrête l'application

Dépendances :
    pip install SpeechRecognition sounddevice numpy scipy
    (utilise sounddevice au lieu de PyAudio pour la capture micro)
"""

import threading
import logging
import time
import re
import io
import wave
import numpy as np
import queue
from typing import Dict, Callable, Optional, List

logger = logging.getLogger(__name__)

# ── Vérification des dépendances ──────────────────────────────────────

SR_AVAILABLE = False
SD_AVAILABLE = False

try:
    import speech_recognition as sr
    SR_AVAILABLE = True
    logger.info("SpeechRecognition disponible.")
except ImportError:
    logger.warning("SpeechRecognition non installé. pip install SpeechRecognition")

try:
    import sounddevice as sd
    SD_AVAILABLE = True
    logger.info("sounddevice disponible (backend micro).")
except ImportError:
    logger.warning("sounddevice non installé. pip install sounddevice")


# ── Carte des commandes vocales ───────────────────────────────────────
# {pattern_regex: action_name}
COMMAND_PATTERNS = {
    r"(lire|lit).*(texte|écran|panneau|text)": "ocr_now",
    r"(décrire|décris|describe).*(scène|environs|scene)": "describe_scene",
    r"(activer|désactiver).*(traduction|translation)": "toggle_translation",
    r"(activer|désactiver).*(guidage|guide)": "toggle_guidance",
    r"(activer|désactiver).*ocr": "toggle_ocr",
    r"(urgence|secours|help)": "emergency",
    r"(aller|go).*(à|vers|to)\s+(.+)": "navigate_to",
    r"(sauvegarder|save).*(position|lieu|ici|here)": "save_position",
    r"(plus\s+rapide|accélérer|speed\s*up|faster)": "speed_up",
    r"(plus\s+lent|ralentir|slow\s*down|slower)": "slow_down",
    r"(arrêter|quitter|stopper|quit|stop|couette)": "quit",
    r"(statut|état|status)": "status",
    r"(lieux|destinations)\s*(disponibles)?": "list_places",
    r"(reconnaître|recognize).*(personne|visage|face)": "recognize_face",
    r"(enregistrer|register).*(personne|visage|face)\s+(.+)": "register_face",
}


class VoiceCommandListener:
    """
    Écoute le microphone et détecte les commandes vocales.

    Utilise sounddevice pour la capture micro et SpeechRecognition
    pour la transcription via Google STT (en ligne) ou Sphinx (hors ligne).
    """

    # Paramètres audio
    SAMPLE_RATE    = 16000   # Hz — suffisant pour la parole
    CHANNELS       = 1       # Mono
    SAMPLE_WIDTH   = 2       # 16 bits (int16)
    LISTEN_TIMEOUT = 5       # secondes max d'attente de parole
    PHRASE_LIMIT   = 5       # secondes max d'enregistrement d'une phrase
    SILENCE_THRESH = 0.01    # seuil RMS en-dessous duquel on considère le silence

    def __init__(self,
                 callbacks: Dict[str, Callable],
                 language: str = "fr-FR",
                 use_offline: bool = False):
        """
        Args:
            callbacks:    Dict {action_name: callable} des actions à déclencher.
            language:     Code langue pour la reconnaissance ("fr-FR", "en-US").
            use_offline:  Si True, utilise PocketSphinx (hors ligne, moins précis).
        """
        self.callbacks   = callbacks
        self.language    = language
        self.use_offline = use_offline
        self.available   = SR_AVAILABLE and SD_AVAILABLE

        self._running    = False
        self._thread     = None
        self._recognizer = None

        if SR_AVAILABLE:
            self._recognizer = sr.Recognizer()

    # ------------------------------------------------------------------ #
    #  Démarrage / Arrêt                                                    #
    # ------------------------------------------------------------------ #

    def start(self) -> bool:
        """Démarre l'écoute des commandes vocales dans un thread."""
        if not self.available:
            if not SR_AVAILABLE:
                logger.warning("SpeechRecognition non disponible.")
            if not SD_AVAILABLE:
                logger.warning("sounddevice non disponible.")
            return False

        # Vérifier qu'un micro est accessible
        try:
            default_input = sd.query_devices(kind='input')
            logger.info(f"Microphone détecté : {default_input['name']}")
            
            # Vérifier si 16000 Hz est supporté, sinon utiliser le taux par défaut du micro
            try:
                sd.check_input_settings(samplerate=self.SAMPLE_RATE, channels=self.CHANNELS, dtype='int16')
            except Exception:
                self.SAMPLE_RATE = int(default_input['default_samplerate'])
                logger.info(f"Taux 16kHz non supporté, utilisation du taux par défaut : {self.SAMPLE_RATE} Hz")

        except Exception as e:
            logger.error(f"Erreur microphone : {e}")
            return False

        # Calibration du bruit ambiant
        try:
            logger.info("Calibration microphone (2 s)...")
            ambient = sd.rec(
                int(2 * self.SAMPLE_RATE),
                samplerate=self.SAMPLE_RATE,
                channels=self.CHANNELS,
                dtype='int16'
            )
            sd.wait()
            # Ajuster le seuil de silence en fonction du bruit ambiant
            rms = np.sqrt(np.mean(ambient.astype(np.float32) ** 2)) / 32768.0
            self.SILENCE_THRESH = max(rms * 2.5, 0.005)
            logger.info(f"Microphone calibré. Seuil de silence : {self.SILENCE_THRESH:.4f}")
        except Exception as e:
            logger.warning(f"Calibration échouée, seuil par défaut : {e}")

        self._running = True
        self._thread  = threading.Thread(
            target=self._listen_loop, name="VoiceCmd", daemon=True
        )
        self._thread.start()
        logger.info(f"Écoute des commandes vocales démarrée ({self.language}).")
        return True

    def stop(self) -> None:
        """Arrête l'écoute."""
        self._running = False
        if self._thread and self._thread.is_alive():
            if threading.current_thread() != self._thread:
                self._thread.join(timeout=3)
        logger.info("Écoute des commandes vocales arrêtée.")

    # ------------------------------------------------------------------ #
    #  Capture audio via sounddevice                                        #
    # ------------------------------------------------------------------ #

    def _audio_to_wav_buffer(self, audio: np.ndarray) -> io.BytesIO:
        """Convertit un array numpy int16 en buffer WAV en mémoire."""
        buf = io.BytesIO()
        with wave.open(buf, 'wb') as wf:
            wf.setnchannels(self.CHANNELS)
            wf.setsampwidth(self.SAMPLE_WIDTH)
            wf.setframerate(self.SAMPLE_RATE)
            wf.writeframes(audio.tobytes())
        buf.seek(0)
        return buf

    # ------------------------------------------------------------------ #
    #  Boucle d'écoute                                                      #
    # ------------------------------------------------------------------ #

    def _listen_loop(self) -> None:
        """Boucle principale d'écoute microphone avec flux continu."""
        q = queue.Queue()

        def audio_callback(indata, frames, time_info, status):
            if status:
                pass # Ignorer les warnings de flux
            q.put(indata.copy())

        try:
            # Capturer en continu avec des blocs de 100 ms
            block_duration = 0.1
            block_size = int(self.SAMPLE_RATE * block_duration)
            
            stream = sd.InputStream(
                samplerate=self.SAMPLE_RATE,
                channels=self.CHANNELS,
                dtype='int16',
                blocksize=block_size,
                callback=audio_callback
            )
            
            with stream:
                while self._running:
                    audio_chunks = []
                    speech_started = False
                    silence_count = 0
                    
                    silence_chunks = int(1.0 / block_duration) # 1.0 seconde de silence pour terminer la phrase
                    max_chunks = int(self.PHRASE_LIMIT / block_duration)

                    # Vider la file d'attente des vieux sons avant de commencer à écouter une nouvelle phrase
                    while not q.empty():
                        try:
                            q.get_nowait()
                        except queue.Empty:
                            break

                    # Enregistrer une phrase
                    while self._running:
                        try:
                            chunk = q.get(timeout=1.0)
                        except queue.Empty:
                            continue

                        rms = np.sqrt(np.mean(chunk.astype(np.float32) ** 2)) / 32768.0

                        if not speech_started:
                            if rms > self.SILENCE_THRESH:
                                speech_started = True
                                audio_chunks.append(chunk)
                                silence_count = 0
                        else:
                            audio_chunks.append(chunk)
                            if rms < self.SILENCE_THRESH:
                                silence_count += 1
                                if silence_count >= silence_chunks:
                                    break   # Fin de la phrase
                            else:
                                silence_count = 0

                            if len(audio_chunks) >= max_chunks:
                                break   # Durée maximale atteinte

                    if not audio_chunks:
                        continue

                    # Fusionner les morceaux et convertir en WAV
                    audio_data = np.concatenate(audio_chunks, axis=0)
                    wav_buf = self._audio_to_wav_buffer(audio_data)

                    try:
                        with sr.AudioFile(wav_buf) as source:
                            audio = self._recognizer.record(source)
                        
                        text = self._recognize(audio)
                        if text:
                            logger.info(f"Commande vocale reçue : '{text}'")
                            self._process(text.lower().strip())
                    except Exception as e:
                        logger.debug(f"Erreur traitement phrase : {e}")

        except Exception as e:
            logger.error(f"Erreur flux audio continu : {e}")

    def _recognize(self, audio) -> Optional[str]:
        """Transcrit l'audio en texte."""
        try:
            if self.use_offline:
                return self._recognizer.recognize_sphinx(audio, language="fr-FR")
            else:
                return self._recognizer.recognize_google(audio, language=self.language)
        except sr.UnknownValueError:
            return None   # Parole non comprise
        except sr.RequestError as e:
            logger.warning(f"STT erreur réseau : {e}")
            return None
        except Exception as e:
            logger.debug(f"Reconnaissance : {e}")
            return None

    # ------------------------------------------------------------------ #
    #  Traitement des commandes                                              #
    # ------------------------------------------------------------------ #

    def _process(self, text: str) -> None:
        """
        Cherche une commande correspondant au texte reconnu.

        Args:
            text: Texte reconnu (en minuscules).
        """
        for pattern, action in COMMAND_PATTERNS.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                logger.info(f"Commande : '{action}'")

                # Actions avec paramètre extrait du texte
                if action == "navigate_to" and match.lastindex and match.lastindex >= 2:
                    destination = match.group(match.lastindex).strip()
                    self._call(action, destination)
                elif action == "register_face" and match.lastindex and match.lastindex >= 2:
                    name = match.group(match.lastindex).strip()
                    self._call(action, name)
                else:
                    self._call(action)
                return   # Une seule commande par phrase

    def _call(self, action: str, *args) -> None:
        """Appelle le callback associé à l'action."""
        cb = self.callbacks.get(action)
        if cb:
            try:
                cb(*args)
            except Exception as e:
                logger.error(f"Erreur callback '{action}' : {e}")
        else:
            logger.debug(f"Action '{action}' sans callback enregistré.")

    # ------------------------------------------------------------------ #
    #  Commande manuelle (test)                                              #
    # ------------------------------------------------------------------ #

    def process_text(self, text: str) -> None:
        """
        Traite une commande texte (utile pour les tests sans microphone).

        Args:
            text: Texte de la commande.
        """
        self._process(text.lower().strip())

    def list_commands(self) -> List[str]:
        """Retourne la liste des commandes disponibles."""
        return [
            "Lire texte",
            "Décrire scène",
            "Activer/Désactiver traduction",
            "Activer/Désactiver guidage",
            "Activer/Désactiver OCR",
            "Urgence",
            "Aller à [lieu]",
            "Sauvegarder position",
            "Plus rapide / Plus lent",
            "Statut",
            "Lieux disponibles",
            "Reconnaître personne",
            "Enregistrer personne [nom]",
            "Arrêter",
        ]

    @property
    def is_running(self) -> bool:
        return self._running and self.available
