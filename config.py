"""
config.py — Fichier de configuration centrale du projet CNN CIFAR-10
======================================================================

RÔLE DE CE FICHIER :
    Ce fichier est le "tableau de bord" du projet.
    Toutes les valeurs importantes (hyperparamètres, chemins de fichiers)
    sont définies ici à un seul endroit.

    Principe d'ingénierie logicielle : "Single Source of Truth"
    (Source Unique de Vérité en français).

    → Si on veut changer la taille des lots (BATCH_SIZE), on modifie SEULEMENT
      ce fichier, et tout le reste du projet s'adapte automatiquement.
    → Cela évite les erreurs d'incohérence entre les fichiers.

UTILISATION DEPUIS UN AUTRE MODULE :
    from config import BATCH_SIZE, CLASS_NAMES
"""

import os  # Module Python standard pour interagir avec le système de fichiers
           # (construction de chemins, accès aux variables d'environnement...)

# ══════════════════════════════════════════════════════════════════════════════
# REPRODUCTIBILITÉ — Graine aléatoire (Random Seed)
# ══════════════════════════════════════════════════════════════════════════════
# En Machine Learning, beaucoup d'opérations utilisent le hasard :
#   - Le mélange (shuffle) des données avant l'entraînement
#   - L'initialisation aléatoire des poids du réseau
#   - Les transformations d'images (rotation, zoom...) dans l'augmentation
#
# En fixant une "graine" (seed = valeur de départ du générateur aléatoire),
# on force ces générateurs à produire la même séquence à chaque exécution.
# Résultat : deux entraînements avec la même graine donneront exactement
# les mêmes résultats — le projet est ainsi reproductible et vérifiable.
# (42 est une valeur classique par convention, mais n'importe quel entier
#  fonctionnerait de la même façon.)
RANDOM_SEED = 42


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION DU DATASET CIFAR-10
# ══════════════════════════════════════════════════════════════════════════════

# NUM_CLASSES (nombre de classes / catégories) :
#   Le modèle doit classer chaque image parmi 10 catégories distinctes.
#   Chaque image appartient à exactement une classe.
NUM_CLASSES = 10

# INPUT_SHAPE (forme / dimensions de l'entrée) :
#   Décrit la taille exacte de chaque image attendue par le réseau.
#   Le réseau refuse toute image d'une autre taille.
#   - Premier  32 : hauteur de l'image en pixels (height en anglais)
#   - Deuxième 32 : largeur de l'image en pixels  (width  en anglais)
#   - 3           : nombre de canaux de couleur — Rouge, Vert, Bleu (RGB)
#   Toutes les images CIFAR-10 font déjà 32×32 pixels, pas de redimensionnement
#   nécessaire lors du chargement.
INPUT_SHAPE = (32, 32, 3)

# CLASS_NAMES (noms des classes) :
#   Liste ordonnée des 10 catégories. L'ORDRE EST CRITIQUE :
#   l'indice (position) dans cette liste correspond à l'étiquette numérique
#   attribuée par CIFAR-10.
#
#   Exemple : si le modèle prédit l'indice 3, on cherche CLASS_NAMES[3] = "chat".
#   Cette liste sert à afficher des résultats lisibles au lieu de chiffres.
CLASS_NAMES = [
    "avion",       # Indice 0 — "airplane"  en anglais
    "voiture",     # Indice 1 — "automobile" en anglais
    "oiseau",      # Indice 2 — "bird"       en anglais
    "chat",        # Indice 3 — "cat"        en anglais
    "cerf",        # Indice 4 — "deer"       en anglais
    "chien",       # Indice 5 — "dog"        en anglais
    "grenouille",  # Indice 6 — "frog"       en anglais
    "cheval",      # Indice 7 — "horse"      en anglais
    "bateau",      # Indice 8 — "ship"       en anglais
    "camion",      # Indice 9 — "truck"      en anglais
]


# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMÈTRES D'ENTRAÎNEMENT
# ══════════════════════════════════════════════════════════════════════════════
# Les hyperparamètres sont des réglages manuels que l'on choisit AVANT
# l'entraînement pour contrôler comment le modèle va apprendre.
# Contrairement aux poids du réseau, ils ne sont pas appris automatiquement.
# Trouver les bons hyperparamètres nécessite de l'expérience et des essais.

# BATCH_SIZE (taille du lot) :
#   Nombre d'images traitées ensemble lors d'une seule mise à jour des poids.
#   À chaque "pas" d'entraînement, le réseau voit BATCH_SIZE images,
#   calcule l'erreur sur ce lot, puis ajuste ses poids.
#
#   Compromis à comprendre :
#   - Valeur petite (ex: 8)  → mises à jour fréquentes mais bruyantes, lent
#   - Valeur grande (ex: 512) → rapide mais consomme beaucoup de RAM
#   - 64 est un bon compromis vitesse / consommation mémoire pour CIFAR-10.
BATCH_SIZE = 64

# EPOCHS (époques) :
#   Nombre maximum de fois où le modèle parcourt l'INTÉGRALITÉ du dataset.
#   1 époque = le réseau a vu une fois chacune des 50 000 images d'entraînement.
#   → Le callback EarlyStopping peut interrompre l'entraînement avant d'atteindre
#     ce maximum si le modèle cesse de progresser.
#   → Mettre une valeur élevée est une "sécurité haute" — EarlyStopping gère l'arrêt.
EPOCHS = 100

# LEARNING_RATE (taux d'apprentissage) :
#   Contrôle la "taille du pas" lors de chaque mise à jour des poids.
#   Après chaque lot, l'optimiseur Adam corrige les poids proportionnellement
#   à ce taux.
#
#   - Trop grand (ex: 0.1)   → le modèle oscille et n'apprend pas correctement.
#   - Trop petit (ex: 0.00001) → l'entraînement est extrêmement lent.
#   - 0.001 est la valeur par défaut recommandée pour Adam sur CIFAR-10.
LEARNING_RATE = 0.001

# EARLY_STOPPING_PATIENCE (patience pour l'arrêt anticipé) :
#   Nombre d'époques consécutives sans amélioration des performances
#   sur la validation avant d'arrêter automatiquement l'entraînement.
#
#   Exemple : avec patience=15, si la val_loss ne diminue pas pendant
#   15 époques de suite → l'entraînement s'arrête.
#   → Évite le surapprentissage (overfitting) et le gaspillage de temps.
EARLY_STOPPING_PATIENCE = 15


# ══════════════════════════════════════════════════════════════════════════════
# CHEMINS DES DOSSIERS ET FICHIERS
# ══════════════════════════════════════════════════════════════════════════════
# Tous les chemins sont construits dynamiquement à partir de la position réelle
# de ce fichier sur le disque. Cela garantit que le projet fonctionne
# quel que soit l'ordinateur ou le dossier où il est installé.

# PROJECT_ROOT (racine du projet) :
#   __file__ → chemin complet de config.py sur le disque
#   os.path.abspath(__file__) → chemin absolu (sans ".." ni ".")
#   os.path.dirname(...)      → dossier contenant config.py = racine du projet
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# MODELS_DIR (dossier des modèles sauvegardés) :
#   os.path.join() assemble des morceaux de chemin de façon compatible
#   avec tous les systèmes d'exploitation (Windows utilise "\", Linux "/").
#   Résultat : <racine_du_projet>/models/
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

# RESULTS_DIR (dossier des résultats) :
#   Dossier principal qui regroupe tous les graphiques et analyses générées.
#   Résultat : <racine_du_projet>/results/
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# PLOTS_DIR (dossier des graphiques) :
#   Contient les courbes d'apprentissage, les exemples de prédiction, etc.
#   Résultat : <racine_du_projet>/results/plots/
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")

# CONFUSION_MATRIX_DIR (dossier de la matrice de confusion) :
#   Dossier dédié au fichier PNG de la matrice de confusion.
#   Résultat : <racine_du_projet>/results/confusion_matrix/
CONFUSION_MATRIX_DIR = os.path.join(RESULTS_DIR, "confusion_matrix")

# BEST_MODEL_PATH (chemin du meilleur modèle sauvegardé) :
#   Chemin complet vers le fichier .keras contenant le modèle.
#   Ce fichier est écrit lors de l'entraînement (par ModelCheckpoint)
#   et relu lors de la prédiction (par load_model).
#   Le format .keras est le format natif recommandé par TensorFlow/Keras.
#   Résultat : <racine_du_projet>/models/best_model.keras
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.keras")
