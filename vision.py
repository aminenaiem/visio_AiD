"""
vision.py — Capture webcam et détection d'objets avec YOLOv8.

Ce module gère :
  - L'accès au flux vidéo via OpenCV.
  - La détection d'objets en temps réel via Ultralytics YOLOv8.
  - L'annotation visuelle enrichie (boîtes colorées, jauge de distance,
    indicateur de mouvement, grille de zones 3×3).
  - Le déclenchement des descriptions vocales via ObjectNarrator.
"""

import cv2
import numpy as np
import logging
import time
from typing import List, Dict, Optional, Tuple, Callable

from narrator import ObjectNarrator

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════ #
#  Dictionnaire étendu : 200+ objets (COCO 80 + extensions)              #
# ══════════════════════════════════════════════════════════════════════ #

LABELS_FR = {
    # ── 80 classes COCO standard ──────────────────────────────────────
    "person":         "personne",       "bicycle":        "vélo",
    "car":            "voiture",        "motorcycle":     "moto",
    "airplane":       "avion",          "bus":            "bus",
    "train":          "train",          "truck":          "camion",
    "boat":           "bateau",         "traffic light":  "feu de circulation",
    "fire hydrant":   "borne incendie", "stop sign":      "panneau stop",
    "parking meter":  "parcmètre",      "bench":          "banc",
    "bird":           "oiseau",         "cat":            "chat",
    "dog":            "chien",          "horse":          "cheval",
    "sheep":          "mouton",         "cow":            "vache",
    "elephant":       "éléphant",       "bear":           "ours",
    "zebra":          "zèbre",          "giraffe":        "girafe",
    "backpack":       "sac à dos",      "umbrella":       "parapluie",
    "handbag":        "sac à main",     "tie":            "cravate",
    "suitcase":       "valise",         "frisbee":        "frisbee",
    "skis":           "skis",           "snowboard":      "snowboard",
    "sports ball":    "ballon",         "kite":           "cerf-volant",
    "baseball bat":   "batte",          "baseball glove": "gant de baseball",
    "skateboard":     "skateboard",     "surfboard":      "planche de surf",
    "tennis racket":  "raquette",       "bottle":         "bouteille",
    "wine glass":     "verre à vin",    "cup":            "tasse",
    "fork":           "fourchette",     "knife":          "couteau",
    "spoon":          "cuillère",       "bowl":           "bol",
    "banana":         "banane",         "apple":          "pomme",
    "sandwich":       "sandwich",       "orange":         "orange",
    "broccoli":       "brocoli",        "carrot":         "carotte",
    "hot dog":        "hot-dog",        "pizza":          "pizza",
    "donut":          "beignet",        "cake":           "gâteau",
    "chair":          "chaise",         "couch":          "canapé",
    "potted plant":   "plante",         "bed":            "lit",
    "dining table":   "table",          "toilet":         "toilettes",
    "tv":             "télévision",     "laptop":         "ordinateur portable",
    "mouse":          "souris",         "remote":         "telecommande",
    "keyboard":       "clavier",        "cell phone":     "telephone",
    "microwave":      "micro-ondes",    "oven":           "four",
    "toaster":        "grille-pain",    "sink":           "évier",
    "refrigerator":   "réfrigérateur",  "book":           "livre",
    "clock":          "horloge",        "vase":           "vase",
    "scissors":       "ciseaux",        "teddy bear":     "nounours",
    "hair drier":     "sèche-cheveux",  "toothbrush":     "brosse à dents",

    # ── Véhicules et transport étendus ────────────────────────────────
    "ambulance":      "ambulance",      "police car":     "voiture de police",
    "fire truck":     "camion de pompiers", "taxi":        "taxi",
    "van":            "camionnette",    "scooter":        "scooter",
    "tram":           "tramway",        "helicopter":     "hélicoptère",
    "wheelchair":     "fauteuil roulant", "stroller":     "poussette",
    "cart":           "chariot",        "trolley":        "caddie",
    "tractor":        "tracteur",       "motorcycle helmet": "casque moto",
    "bicycle helmet": "casque vélo",

    # ── Mobilier urbain et signalétique ───────────────────────────────
    "crosswalk":      "passage piéton", "sidewalk":       "trottoir",
    "curb":           "bordure",        "manhole":        "bouche d'égout",
    "pole":           "poteau",         "lamp post":      "lampadaire",
    "bollard":        "borne",          "barrier":        "barrière",
    "fence":          "clôture",        "gate":           "portail",
    "stairs":         "escalier",       "ramp":           "rampe",
    "elevator":       "ascenseur",      "escalator":      "escalator",
    "door":           "porte",          "window":         "fenêtre",
    "wall":           "mur",            "pillar":         "pilier",
    "trash can":      "poubelle",       "recycling bin":  "bac de recyclage",
    "mailbox":        "boîte aux lettres", "phone booth": "cabine téléphonique",
    "atm":            "distributeur",   "vending machine":"distributeur automatique",
    "speed bump":     "dos d'âne",      "road sign":      "panneau routier",
    "street sign":    "plaque de rue",  "construction cone": "cône de chantier",
    "construction barrier": "barrière de chantier",

    # ── Mobilier intérieur ────────────────────────────────────────────
    "desk":           "bureau",         "shelf":          "étagère",
    "bookshelf":      "bibliothèque",   "cabinet":        "armoire",
    "drawer":         "tiroir",         "wardrobe":       "penderie",
    "mirror":         "miroir",         "curtain":        "rideau",
    "carpet":         "tapis",          "rug":            "tapis de sol",
    "pillow":         "coussin",        "blanket":        "couverture",
    "mattress":       "matelas",        "stool":          "tabouret",
    "armchair":       "fauteuil",       "rocking chair":  "chaise à bascule",
    "coffee table":   "table basse",    "nightstand":     "table de nuit",
    "lamp":           "lampe",          "chandelier":     "lustre",
    "fan":            "ventilateur",    "radiator":       "radiateur",
    "air conditioner":"climatiseur",    "fireplace":      "cheminée",

    # ── Électronique et appareils ─────────────────────────────────────
    "tablet":         "tablette",       "monitor":        "moniteur",
    "printer":        "imprimante",     "speaker":        "enceinte",
    "headphones":     "casque audio",   "camera":         "caméra",
    "projector":      "projecteur",     "router":         "routeur",
    "charger":        "chargeur",       "power bank":     "batterie externe",
    "usb cable":      "câble USB",      "extension cord": "rallonge",
    "switch":         "interrupteur",   "outlet":         "prise électrique",
    "smoke detector": "détecteur de fumée", "thermostat": "thermostat",
    "remote control": "télécommande",   "game controller":"manette de jeu",
    "drone":          "drone",          "robot vacuum":   "aspirateur robot",
    "washing machine":"machine à laver","dryer":          "sèche-linge",
    "iron":           "fer à repasser", "vacuum cleaner": "aspirateur",

    # ── Cuisine et salle de bain ──────────────────────────────────────
    "faucet":         "robinet",        "shower":         "douche",
    "bathtub":        "baignoire",      "towel":          "serviette",
    "soap":           "savon",          "shampoo":        "shampooing",
    "toilet paper":   "papier toilette","trash bag":      "sac poubelle",
    "sponge":         "éponge",         "pan":            "poêle",
    "pot":            "casserole",      "cutting board":  "planche à découper",
    "blender":        "mixeur",         "kettle":         "bouilloire",
    "coffee maker":   "cafetière",      "dishwasher":     "lave-vaisselle",
    "plate":          "assiette",       "glass":          "verre",
    "mug":            "mug",            "tray":           "plateau",
    "napkin":         "serviette de table", "can opener":  "ouvre-boîte",
    "corkscrew":      "tire-bouchon",   "whisk":          "fouet",
    "spatula":        "spatule",        "ladle":          "louche",
    "colander":       "passoire",       "rolling pin":    "rouleau à pâtisserie",

    # ── Aliments détaillés ────────────────────────────────────────────
    "bread":          "pain",           "rice":           "riz",
    "pasta":          "pâtes",          "egg":            "œuf",
    "cheese":         "fromage",        "butter":         "beurre",
    "milk":           "lait",           "juice":          "jus",
    "water bottle":   "bouteille d'eau","soda":           "soda",
    "coffee":         "café",           "tea":            "thé",
    "chocolate":      "chocolat",       "candy":          "bonbon",
    "ice cream":      "glace",          "yogurt":         "yaourt",
    "cereal":         "céréales",       "soup":           "soupe",
    "salad":          "salade",         "steak":          "steak",
    "chicken":        "poulet",         "fish":           "poisson",
    "shrimp":         "crevette",       "fries":          "frites",
    "burger":         "hamburger",      "wrap":           "wrap",
    "sushi":          "sushi",          "fruit":          "fruit",
    "vegetable":      "légume",         "nut":            "noix",
    "jam":            "confiture",      "honey":          "miel",
    "oil":            "huile",          "vinegar":        "vinaigre",
    "salt":           "sel",            "pepper":         "poivre",
    "sugar":          "sucre",          "flour":          "farine",
    "tomato":         "tomate",         "potato":         "pomme de terre",
    "onion":          "oignon",         "garlic":         "ail",
    "lemon":          "citron",         "watermelon":     "pastèque",
    "grape":          "raisin",         "strawberry":     "fraise",
    "pineapple":      "ananas",         "mango":          "mangue",
    "peach":          "pêche",          "pear":           "poire",
    "cherry":         "cerise",         "coconut":        "noix de coco",

    # ── Vêtements et accessoires ──────────────────────────────────────
    "hat":            "chapeau",        "cap":            "casquette",
    "helmet":         "casque",         "glasses":        "lunettes",
    "sunglasses":     "lunettes de soleil", "mask":       "masque",
    "scarf":          "écharpe",        "gloves":         "gants",
    "jacket":         "veste",          "coat":           "manteau",
    "shirt":          "chemise",        "t-shirt":        "t-shirt",
    "sweater":        "pull",           "dress":          "robe",
    "skirt":          "jupe",           "pants":          "pantalon",
    "jeans":          "jean",           "shorts":         "short",
    "shoe":           "chaussure",      "boot":           "botte",
    "sneaker":        "basket",         "sandal":         "sandale",
    "belt":           "ceinture",       "watch":          "montre",
    "ring":           "bague",          "necklace":       "collier",
    "bracelet":       "bracelet",       "earring":        "boucle d'oreille",
    "wallet":         "portefeuille",   "purse":          "sac",
    "bag":            "sac",

    # ── Outils et jardinage ───────────────────────────────────────────
    "hammer":         "marteau",        "screwdriver":    "tournevis",
    "wrench":         "clé à molette",  "pliers":         "pince",
    "saw":            "scie",           "drill":          "perceuse",
    "nail":           "clou",           "screw":          "vis",
    "tape measure":   "mètre ruban",   "level":          "niveau",
    "ladder":         "échelle",        "shovel":         "pelle",
    "rake":           "râteau",         "hose":           "tuyau d'arrosage",
    "lawn mower":     "tondeuse",       "wheelbarrow":    "brouette",
    "broom":          "balai",          "mop":            "serpillère",
    "bucket":         "seau",           "paint brush":    "pinceau",
    "flashlight":     "lampe de poche", "rope":           "corde",
    "chain":          "chaîne",         "lock":           "cadenas",
    "key":            "clé",            "toolbox":        "boîte à outils",

    # ── Instruments de musique ────────────────────────────────────────
    "guitar":         "guitare",        "piano":          "piano",
    "violin":         "violon",         "drum":           "tambour",
    "flute":          "flûte",          "trumpet":        "trompette",
    "saxophone":      "saxophone",      "microphone":     "microphone",

    # ── Animaux étendus ───────────────────────────────────────────────
    "rabbit":         "lapin",          "hamster":        "hamster",
    "parrot":         "perroquet",      "fish":           "poisson",
    "turtle":         "tortue",         "snake":          "serpent",
    "frog":           "grenouille",     "butterfly":      "papillon",
    "bee":            "abeille",        "spider":         "araignée",
    "ant":            "fourmi",         "mouse animal":   "souris (animal)",
    "duck":           "canard",         "goose":          "oie",
    "rooster":        "coq",            "donkey":         "âne",
    "camel":          "chameau",        "deer":           "cerf",
    "wolf":           "loup",           "fox":            "renard",
    "lion":           "lion",           "tiger":          "tigre",
    "monkey":         "singe",          "gorilla":        "gorille",
    "penguin":        "pingouin",       "dolphin":        "dauphin",
    "whale":          "baleine",        "shark":          "requin",
    "octopus":        "pieuvre",        "crab":           "crabe",
    "snail":          "escargot",

    # ── Médical et accessibilité ──────────────────────────────────────
    "cane":           "canne",          "crutch":         "béquille",
    "walker":         "déambulateur",   "guide dog":      "chien guide",
    "hearing aid":    "appareil auditif","oxygen tank":   "bouteille d'oxygène",
    "first aid kit":  "trousse de secours", "bandage":    "bandage",
    "medicine":       "médicament",     "pill":           "pilule",
    "syringe":        "seringue",       "thermometer":    "thermomètre",
    "stethoscope":    "stéthoscope",    "blood pressure monitor": "tensiomètre",

    # ── Jouets et loisirs ─────────────────────────────────────────────
    "toy":            "jouet",          "doll":           "poupée",
    "puzzle":         "puzzle",         "board game":     "jeu de société",
    "playing cards":  "cartes à jouer", "dice":           "dés",
    "balloon toy":    "ballon gonflable","bicycle pump":  "pompe à vélo",
    "tent":           "tente",          "sleeping bag":   "sac de couchage",
    "fishing rod":    "canne à pêche",  "binoculars":     "jumelles",
    "compass":        "boussole",       "map":            "carte",

    # ── Papeterie et bureau ───────────────────────────────────────────
    "pen":            "stylo",          "pencil":         "crayon",
    "eraser":         "gomme",          "ruler":          "règle",
    "notebook":       "cahier",         "folder":         "dossier",
    "stapler":        "agrafeuse",      "tape":           "scotch",
    "envelope":       "enveloppe",      "stamp":          "timbre",
    "calculator":     "calculatrice",   "whiteboard":     "tableau blanc",
    "marker":         "marqueur",       "paper":          "papier",
    "newspaper":      "journal",        "magazine":       "magazine",

    # ── Conteneurs et emballages ──────────────────────────────────────
    "box":            "boîte",          "package":        "colis",
    "bag plastic":    "sac plastique",  "container":      "conteneur",
    "jar":            "bocal",          "can":            "canette",
    "barrel":         "tonneau",        "basket":         "panier",
    "crate":          "caisse",
}

# ── Couleurs BGR par catégorie sémantique ─────────────────────────────
CATEGORY_COLORS = {
    "danger":      (0,   0,   255),   # Rouge vif
    "person":      (0,   165, 255),   # Orange
    "vehicle":     (30,  80,  255),   # Rouge-bleu
    "animal":      (255, 160, 0  ),   # Bleu clair
    "furniture":   (0,   200, 60 ),   # Vert
    "food":        (200, 0,   200),   # Magenta
    "electronic":  (255, 200, 50 ),   # Cyan-jaune
    "tool":        (150, 100, 0  ),   # Bleu-vert
    "medical":     (0,   255, 180),   # Vert clair
    "clothing":    (200, 100, 255),   # Violet
    "default":     (0,   220, 220),   # Jaune
}

_VEHICLES  = {"voiture","camion","bus","moto","vélo","train","avion","bateau",
              "ambulance","voiture de police","camion de pompiers","taxi",
              "camionnette","scooter","tramway","hélicoptère","tracteur"}
_ANIMALS   = {"chien","chat","cheval","oiseau","vache","mouton","ours","éléphant",
              "zèbre","girafe","lapin","perroquet","tortue","serpent","canard",
              "singe","lion","tigre","loup","renard","dauphin","pingouin",
              "chameau","cerf","âne","grenouille","papillon","escargot"}
_FURNITURE = {"chaise","canapé","lit","table","banc","bureau","étagère",
              "armoire","fauteuil","tabouret","table basse","table de nuit"}
_FOOD      = {"bouteille","tasse","pomme","banane","pizza","sandwich","gâteau",
              "pain","fromage","lait","chocolat","glace","hamburger","frites",
              "sushi","salade","soupe","steak","poulet","poisson","œuf",
              "orange","carotte","brocoli","tomate","citron","fraise","raisin",
              "pastèque","mangue","poire","pêche","ananas","beignet","hot-dog"}
_DANGER    = {"voiture","camion","bus","moto","cheval","feu de circulation",
              "ambulance","voiture de police","camion de pompiers","scooter",
              "tracteur","tramway"}
_ELECTRONICS = {"télévision","ordinateur portable","téléphone","tablette",
                "moniteur","imprimante","enceinte","casque audio","caméra",
                "drone","aspirateur robot","machine à laver"}
_TOOLS     = {"marteau","tournevis","clé à molette","pince","scie","perceuse",
              "échelle","pelle","râteau","tondeuse","balai","seau","ciseaux"}
_MEDICAL   = {"canne","béquille","déambulateur","fauteuil roulant","chien guide",
              "trousse de secours","médicament","seringue","thermomètre"}
_CLOTHING  = {"chapeau","casquette","casque","lunettes","lunettes de soleil",
              "masque","écharpe","gants","veste","manteau","chaussure"}
_SIGNAGE   = {"panneau stop","feu de circulation","panneau routier",
              "plaque de rue","cône de chantier","barrière de chantier",
              "dos d'âne","passage piéton"}


class VisionDetector:
    """
    Détecteur d'objets en temps réel avec descriptions vocales enrichies.
    """

    def __init__(self,
                 camera_index:      int   = 0,
                 width:             int   = 640,
                 height:            int   = 480,
                 fps:               int   = 30,
                 model_name:        str   = "yolov8n.pt",
                 confidence:        float = 0.5,
                 announce_interval: float = 3.0,
                 on_announce:       Optional[Callable] = None,
                 on_detection:      Optional[Callable] = None):
        """
        Args:
            on_announce:  Callback(text: str, priority: str) pour les annonces vocales.
            on_detection: Callback(detections: list) pour accès aux données brutes.
        """
        self.camera_index = camera_index
        self.width        = width
        self.height       = height
        self.fps          = fps
        self.model_name   = model_name
        self.confidence   = confidence
        self.on_announce  = on_announce
        self.on_detection = on_detection

        self._cap          = None
        self._model        = None
        self._frame_count  = 0
        self._last_detections: List[Dict] = []

        # Narrateur vocal
        self._narrator = ObjectNarrator(
            announce_interval = announce_interval,
            danger_interval   = 1.2,
            max_objects_desc  = 4,
        )

        self._load_model()

    # ------------------------------------------------------------------ #
    #  Chargement du modèle                                                 #
    # ------------------------------------------------------------------ #

    def _load_model(self) -> None:
        try:
            from ultralytics import YOLO
            logger.info(f"Chargement du modèle {self.model_name}...")
            self._model = YOLO(self.model_name)
            logger.info("Modèle YOLO chargé avec succès.")
        except ImportError:
            logger.error("ultralytics non installé : pip install ultralytics")
        except Exception as e:
            logger.error(f"Erreur chargement YOLO : {e}")

    # ------------------------------------------------------------------ #
    #  Gestion caméra                                                        #
    # ------------------------------------------------------------------ #

    def open_camera(self) -> bool:
        try:
            self._cap = cv2.VideoCapture(self.camera_index)
            if not self._cap.isOpened():
                return False
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_FPS,          self.fps)
            w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            logger.info(f"Caméra ouverte : {w}×{h}")
            return True
        except Exception as e:
            logger.error(f"Erreur ouverture caméra : {e}")
            return False

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self._cap or not self._cap.isOpened():
            return False, None
        ret, frame = self._cap.read()
        if ret:
            self._frame_count += 1
        return ret, frame

    def release(self) -> None:
        if self._cap:
            self._cap.release()
        cv2.destroyAllWindows()
        logger.info("Caméra libérée.")

    # ------------------------------------------------------------------ #
    #  Détection + narration                                                #
    # ------------------------------------------------------------------ #

    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Détecte les objets et déclenche les annonces vocales.

        Retourne la liste des détections enrichies avec :
        label_en, label_fr, confidence, bbox, zone, area_ratio.
        """
        if not self._model:
            return []

        h, w = frame.shape[:2]

        try:
            results = self._model(frame, conf=self.confidence, verbose=False)
            detections = []

            for result in results:
                if result.boxes is None:
                    continue
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf      = float(box.conf[0])
                    cls_id    = int(box.cls[0])
                    label_en  = result.names.get(cls_id, "unknown")
                    label_fr  = LABELS_FR.get(label_en, label_en)
                    cx        = (x1 + x2) // 2
                    col       = min(int(cx / w * 3), 2)
                    zone      = ["gauche", "centre", "droite"][col]
                    area_ratio= ((x2-x1) * (y2-y1)) / (w * h)

                    detections.append({
                        "label_en":   label_en,
                        "label_fr":   label_fr,
                        "confidence": conf,
                        "bbox":       (x1, y1, x2, y2),
                        "zone":       zone,
                        "area_ratio": area_ratio,
                    })

            detections.sort(key=lambda d: d["area_ratio"], reverse=True)
            self._last_detections = detections

            # Callback données brutes
            if detections and self.on_detection:
                self.on_detection(detections)

            # Narrateur → annonce vocale
            if detections and self.on_announce:
                narration = self._narrator.process(detections, w, h)
                if narration:
                    self.on_announce(narration["text"], narration["priority"])

            return detections

        except Exception as e:
            logger.error(f"Erreur détection : {e}")
            return []

    def describe_scene_now(self, frame: np.ndarray) -> str:
        """
        Génère une description complète immédiate de la scène.
        Réinitialise le narrateur pour autoriser une prochaine annonce rapide.
        """
        if not self._last_detections:
            return "Je ne vois rien de particulier pour l'instant."
        h, w = frame.shape[:2]
        text = self._narrator.describe_scene(self._last_detections, w, h)
        self._narrator.reset()
        return text

    def reset_narrator(self) -> None:
        """Réinitialise l'historique du narrateur."""
        self._narrator.reset()

    # ------------------------------------------------------------------ #
    #  Annotation visuelle                                                  #
    # ------------------------------------------------------------------ #

    def draw_detections(self, frame: np.ndarray,
                        detections: List[Dict]) -> np.ndarray:
        """
        Dessine les boîtes, étiquettes, jauge de distance et flèches de mouvement.
        """
        output = frame.copy()
        h, w   = output.shape[:2]

        # ── Grille 3×3 légère ─────────────────────────────────────────
        for col in range(1, 3):
            cv2.line(output, (col * w // 3, 0), (col * w // 3, h), (45, 45, 45), 1)
        for row in range(1, 3):
            cv2.line(output, (0, row * h // 3), (w, row * h // 3), (45, 45, 45), 1)

        # Labels de zones discrets
        zone_labels_pos = [
            ("G",  8,           h//2), ("C",  w//2 - 5, h//2),
            ("D",  2*w//3 + 8,  h//2),
        ]
        for label, x, y in zone_labels_pos:
            cv2.putText(output, label, (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (60, 60, 60), 1)

        # ── Objets ────────────────────────────────────────────────────
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            label_fr = det["label_fr"]
            conf     = det["confidence"]
            area     = det["area_ratio"]
            movement = det.get("movement", "new")

            color     = self._get_color(det["label_en"], label_fr, area)
            thickness = max(1, min(4, int(area * 18)))

            # Boîte
            cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)

            # Étiquette
            dist_label = self._dist_label(area)
            move_icon  = {"approaching": " ↓", "receding": " ↑",
                          "static": "",        "new": ""}
            tag = f"{label_fr} {conf:.0%} [{dist_label}]{move_icon.get(movement,'')}"

            scale = 0.42
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            ty = max(y1 - 4, th + 6)
            cv2.rectangle(output, (x1, ty - th - 5), (x1 + tw + 6, ty), color, -1)
            cv2.putText(output, tag, (x1 + 3, ty - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)

            # Jauge de proximité (barre latérale droite)
            self._draw_proximity_bar(output, x2 + 3, y1, y2, area, color)

            # Flèche de mouvement sur le centre de la boîte
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            if movement == "approaching":
                self._draw_triangle(output, cx, cy, "down", color)
            elif movement == "receding":
                self._draw_triangle(output, cx, cy, "up",   color)

        return output

    def _draw_proximity_bar(self, frame, x, y1, y2, area, color):
        """Barre verticale indiquant la proximité (vert → rouge)."""
        bh     = y2 - y1
        filled = min(int(area * bh * 5), bh)
        cv2.rectangle(frame, (x, y1), (x + 5, y2), (35, 35, 35), -1)
        if filled > 0:
            r = min(255, int(area * 1200))
            g = max(0,   255 - int(area * 1200))
            cv2.rectangle(frame, (x, y2 - filled), (x + 5, y2), (0, g, r), -1)
        cv2.rectangle(frame, (x, y1), (x + 5, y2), (80, 80, 80), 1)

    def _draw_triangle(self, frame, cx, cy, direction, color):
        """Petit triangle de direction de mouvement."""
        if direction == "down":
            pts = np.array([[cx-7,cy-9],[cx+7,cy-9],[cx,cy+9]])
        else:
            pts = np.array([[cx-7,cy+9],[cx+7,cy+9],[cx,cy-9]])
        cv2.fillPoly(frame, [pts], color)

    def draw_overlay(self, frame: np.ndarray,
                     fps: float = 0,
                     ocr_active: bool = False,
                     tts_busy: bool = False) -> np.ndarray:
        """HUD en bas de l'image."""
        output = frame.copy()
        h, w   = output.shape[:2]

        # Fond
        overlay = output.copy()
        cv2.rectangle(overlay, (0, h - 48), (w, h), (12, 12, 12), -1)
        cv2.addWeighted(overlay, 0.75, output, 0.25, 0, output)

        fps_color = (0,255,0) if fps>=20 else (0,165,255) if fps>=10 else (0,0,255)
        cv2.putText(output, f"FPS:{fps:.0f}", (6, h-28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, fps_color, 1)

        n = len(self._last_detections)
        cv2.putText(output, f"Obj:{n}", (70, h-28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,220,220), 1)

        ocr_c = (0,255,200) if ocr_active else (70,70,70)
        cv2.putText(output, "OCR", (w//2-18, h-28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, ocr_c, 1)

        tts_c = (0,165,255) if tts_busy else (70,70,70)
        cv2.putText(output, "TTS", (w-50, h-28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, tts_c, 1)

        # Légende
        cv2.putText(output,
                    "↓=approche  ↑=recul  [TRES PROCHE/proche/a portee/loin]",
                    (6, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (100, 100, 100), 1)

        return output

    # Rétrocompatibilité avec main.py (ancien callback on_detection)
    @staticmethod
    def build_announcement(detections: List[Dict], max_objects: int = 3) -> str:
        """Conservé pour rétrocompatibilité. Préférer le callback on_announce."""
        if not detections:
            return ""
        labels = [d["label_fr"] for d in detections[:max_objects]]
        return "Détecté : " + ", ".join(labels) + "."

    # ------------------------------------------------------------------ #
    #  Helpers                                                              #
    # ------------------------------------------------------------------ #

    def _get_color(self, label_en, label_fr, area):
        if label_fr in _DANGER and area > 0.12:
            return CATEGORY_COLORS["danger"]
        if label_en == "person":
            return CATEGORY_COLORS["person"]
        if label_fr in _VEHICLES:
            return CATEGORY_COLORS["vehicle"]
        if label_fr in _ANIMALS:
            return CATEGORY_COLORS["animal"]
        if label_fr in _FURNITURE:
            return CATEGORY_COLORS["furniture"]
        if label_fr in _FOOD:
            return CATEGORY_COLORS["food"]
        return CATEGORY_COLORS["default"]

    def _dist_label(self, area: float) -> str:
        if area > 0.20: return "TRES PROCHE"
        if area > 0.08: return "proche"
        if area > 0.03: return "à portée"
        return "loin"

    @property
    def is_camera_open(self):
        return self._cap is not None and self._cap.isOpened()

    @property
    def is_model_loaded(self):
        return self._model is not None

    @property
    def frame_count(self):
        return self._frame_count

    @property
    def last_detections(self):
        return self._last_detections
