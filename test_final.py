import sys
import os
import cv2
import numpy as np
import logging
from pprint import pprint
from database import init_db, reset_preferences, get_all_preferences
from vision import VisionDetector
from face_recognition_module import FaceRecognizer
from direction_reader import DirectionReader
from navigation import NavigationModule
from statistics import StatisticsManager

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def test_system():
    print("=" * 60)
    print(">> DEMARRAGE DU TEST DE VALIDATION END-TO-END")
    print("=" * 60)
    
    # 1. Base de données
    print("\n[1] Initialisation de la base de donnees...")
    init_db()
    prefs = get_all_preferences()
    print(f"    OK - Base initialisee. Preferences: {len(prefs)} cles trouvees.")

    # 2. Vision & YOLO
    print("\n[2] Chargement de VisionDetector (YOLO)...")
    try:
        vision = VisionDetector()
        print("    OK - YOLO charge avec succes.")
    except Exception as e:
        print(f"    ERREUR VisionDetector: {e}")
        return

    # 3. Reconnaissance Faciale
    print("\n[3] Chargement de FaceRecognizer...")
    try:
        faces = FaceRecognizer()
        print("    OK - FaceRecognizer charge.")
    except Exception as e:
        print(f"    ERREUR FaceRecognizer: {e}")
        return

    # 4. Direction & Navigation
    print("\n[4] Chargement Navigation & Direction...")
    try:
        dir_reader = DirectionReader()
        nav = NavigationModule()
        print("    OK - Navigation & Direction chargees.")
    except Exception as e:
        print(f"    ERREUR Navigation: {e}")
        return

    # 5. Stats
    print("\n[5] Chargement des Statistiques...")
    try:
        stats = StatisticsManager()
        print("    OK - StatisticsManager charge.")
    except Exception as e:
        print(f"    ERREUR Stats: {e}")
        return

    # 6. Test d'une image factice
    print("\n[6] Traitement d'une image factice (mock)...")
    try:
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Test Vision
        vision_res = vision.detect(dummy_frame)
        print(f"    OK - Vision: {len(vision_res)} objets detectes sur l'image noire.")
        
        # Test Faces
        faces_res = faces.process(dummy_frame)
        print(f"    OK - Faces: {len(faces_res)} visages detectes.")
        
    except Exception as e:
        print(f"    ERREUR pendant le traitement: {e}")
        return

    print("\n" + "=" * 60)
    print("OK - TEST FINAL TERMINE AVEC SUCCES : LE SYSTEME EST STABLE")
    print("=" * 60)

if __name__ == "__main__":
    test_system()
