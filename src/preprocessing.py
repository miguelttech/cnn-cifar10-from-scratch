"""
src/preprocessing.py — Prétraitement des étiquettes (labels)
=============================================================

RÔLE DE CE FICHIER :
    Ce module prépare les ÉTIQUETTES (labels) du dataset pour l'entraînement.

    Une étiquette est la "réponse correcte" associée à chaque image.
    Dans CIFAR-10, les étiquettes sont des entiers de 0 à 9 :
        0 = avion, 1 = voiture, 2 = oiseau, ... 9 = camion

POURQUOI CE MODULE EST-IL SÉPARÉ ?
    Principe de "Séparation des Responsabilités" (SoC — Separation of Concerns) :
    chaque fichier a une tâche précise et limitée.
    → data_loader.py  charge les données brutes
    → preprocessing.py prépare les étiquettes
    → augmentation.py  normalise les images à la volée

NOTE IMPORTANTE SUR LA NORMALISATION DES IMAGES :
    Dans une version antérieure, ce module normalisait aussi les images
    (pixels de [0-255] vers [0.0-1.0]). Cette opération a été déplacée
    dans augmentation.py (via tf.data.Dataset) pour réduire la consommation RAM.
    Ici, X_train et X_test sont retournés SANS modification.
"""

import numpy as np                          # NumPy : manipulation de tableaux numériques
from tensorflow.keras.utils import to_categorical  # Encodage One-Hot des étiquettes

from config import NUM_CLASSES              # Nombre de classes = 10 (CIFAR-10)


def preprocess(X_train, X_test, y_train, y_test):
    """
    Applique le prétraitement sur les étiquettes du dataset.

    Cette fonction reçoit les données brutes et retourne les étiquettes
    converties au format One-Hot, prêtes pour l'entraînement du modèle.

    QU'EST-CE QUE L'ENCODAGE ONE-HOT ?
        "One-Hot" signifie "un seul à 1, les autres à 0".
        Le modèle ne peut pas travailler directement avec des entiers (0, 3, 7...)
        car cela impliquerait un ordre entre les classes (7 > 3 > 0) qui n'existe pas.
        L'encodage One-Hot représente chaque classe comme un vecteur binaire :

            Entier 0 (avion)     → [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            Entier 3 (chat)      → [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
            Entier 9 (camion)    → [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]

        Ce format est requis par la fonction de coût "categorical_crossentropy".

    Paramètres :
        X_train : tableau NumPy (50000, 32, 32, 3) — images d'entraînement brutes
        X_test  : tableau NumPy (10000, 32, 32, 3) — images de test brutes
        y_train : tableau NumPy (50000, 1)          — étiquettes d'entraînement (entiers 0-9)
        y_test  : tableau NumPy (10000, 1)          — étiquettes de test (entiers 0-9)

    Retourne :
        X_train    : identique à l'entrée (images non modifiées)
        X_test     : identique à l'entrée (images non modifiées)
        y_train_enc : tableau NumPy (50000, 10) — étiquettes d'entraînement en One-Hot
        y_test_enc  : tableau NumPy (10000, 10) — étiquettes de test en One-Hot
    """
    print("[INFO] Prétraitement des étiquettes (One-Hot Encoding)...")

    # to_categorical() : convertit un tableau d'entiers en matrice One-Hot.
    # Paramètre num_classes=NUM_CLASSES=10 → chaque vecteur a exactement 10 éléments.
    y_train_enc = to_categorical(y_train, num_classes=NUM_CLASSES)
    # Avant : y_train.shape = (50000, 1) — chaque élément est un entier de 0 à 9
    # Après : y_train_enc.shape = (50000, 10) — chaque élément est un vecteur binaire

    y_test_enc = to_categorical(y_test, num_classes=NUM_CLASSES)
    # Avant : y_test.shape = (10000, 1)
    # Après : y_test_enc.shape = (10000, 10)

    # NOTE : X_train et X_test sont retournés sans modification.
    # La normalisation des pixels (/ 255.0) se fait :
    #   - Pour X_train : dans le pipeline tf.data de augmentation.py (à la volée)
    #   - Pour X_test  : directement dans main.py avant l'évaluation finale
    return X_train, X_test, y_train_enc, y_test_enc
