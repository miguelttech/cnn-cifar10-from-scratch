"""
main.py — Point d'entrée principal du projet CNN CIFAR-10
===========================================================

RÔLE DE CE FICHIER :
    C'est le "chef d'orchestre" du projet. Il ne contient pas de logique
    spécifique — il coordonne tous les autres modules en appelant leurs
    fonctions dans le bon ordre.

    Ce fichier s'utilise en ligne de commande avec un argument --mode :

    ┌─────────────────────────────────────────────────────────────────────┐
    │  Commande                                    │ Action               │
    ├──────────────────────────────────────────────┼──────────────────────┤
    │  python main.py --mode train                 │ Entraîner le modèle  │
    │  python main.py --mode evaluate              │ Évaluer le modèle    │
    │  python main.py --mode predict --image X.jpg │ Prédire une image    │
    └─────────────────────────────────────────────────────────────────────┘

STRUCTURE DU CODE :
    1. Imports et fixation des graines aléatoires
    2. Fonction run_full_pipeline() — pipeline complet d'entraînement
    3. Fonction run_evaluate_only() — évaluation sans réentraînement
    4. Bloc principal if __name__ == "__main__" — lecture des arguments
"""

import os           # Module système : gestion des chemins et fichiers
import sys          # Module système : gestion du processus Python (sys.exit...)
import argparse     # Module pour analyser les arguments de la ligne de commande
import random       # Générateur de nombres aléatoires standard Python
import gc           # gc = Garbage Collector (Collecteur de mémoire en français)
                    # Permet de libérer manuellement la RAM non utilisée
import numpy as np  # NumPy (Numerical Python) : calcul sur tableaux multidimensionnels
import matplotlib   # Bibliothèque de création de graphiques et visualisations

# matplotlib.use("Agg") doit impérativement être appelé AVANT tout autre import
# de matplotlib.pyplot.
# "Agg" = moteur de rendu sans interface graphique (Anti-Grain Geometry).
# Empêche l'ouverture de fenêtres de graphiques qui bloqueraient le programme,
# particulièrement utile lors de l'exécution sur un serveur ou en script.
matplotlib.use("Agg")

import tensorflow as tf  # TensorFlow : framework principal de Deep Learning


# ══════════════════════════════════════════════════════════════════════════════
# FIXATION DES GRAINES ALÉATOIRES — Reproductibilité complète
# ══════════════════════════════════════════════════════════════════════════════
# Python, NumPy et TensorFlow ont chacun leur propre générateur aléatoire.
# Pour des résultats parfaitement reproductibles, il faut fixer les 4 graines
# AVANT tout import des modules du projet.

SEED = 42  # Valeur de la graine (seed) — la même valeur est utilisée partout

random.seed(SEED)              # Fixe la graine du module random standard Python
np.random.seed(SEED)           # Fixe la graine du générateur aléatoire NumPy
tf.random.set_seed(SEED)       # Fixe la graine de tous les générateurs TensorFlow
os.environ["PYTHONHASHSEED"] = str(SEED)  # Fixe la graine des fonctions de hachage Python
                                           # (évite les variations d'ordre dans les dicts/sets)


# ══════════════════════════════════════════════════════════════════════════════
# IMPORTS DES MODULES DU PROJET
# ══════════════════════════════════════════════════════════════════════════════
# On importe uniquement les fonctions et constantes nécessaires depuis chaque module.
# Cette approche (import sélectif) rend le code plus lisible et évite
# de charger inutilement tout le contenu d'un module.

from config import (
    BATCH_SIZE,       # Taille du lot d'images (64 images traitées simultanément)
    EPOCHS,           # Nombre maximum d'époques d'entraînement (100)
    NUM_CLASSES,      # Nombre de classes de classification (10 pour CIFAR-10)
    CLASS_NAMES,      # Liste ordonnée des noms des 10 classes
    BEST_MODEL_PATH,  # Chemin du fichier .keras du meilleur modèle sauvegardé
    MODELS_DIR        # Dossier où sont enregistrés les modèles
)

# to_categorical : convertit une étiquette entière en vecteur One-Hot
# Exemple : 3 → [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
from tensorflow.keras.utils import to_categorical

# Import de chaque fonction utilitaire depuis les modules du package src/
from src.data_loader   import load_cifar10, show_sample_images, show_class_distribution
from src.preprocessing import preprocess
from src.augmentation  import get_data_generators
from src.model         import build_cnn_model, print_model_summary
from src.train         import compile_model, train_model
from src.evaluate      import (
    plot_training_history,       # Génère les courbes d'évolution loss/accuracy
    evaluate_model,              # Calcule les métriques sur le jeu de test
    plot_confusion_matrix,       # Génère et sauvegarde la matrice de confusion
    show_prediction_samples      # Affiche des exemples de prédictions visuelles
)
from src.predict import predict_image  # Classifie une image externe (hors dataset)


# ══════════════════════════════════════════════════════════════════════════════
# FONCTION : run_full_pipeline
# ══════════════════════════════════════════════════════════════════════════════
def run_full_pipeline():
    """
    Exécute le pipeline complet : chargement → prétraitement → entraînement → évaluation.

    Un "pipeline" (littéralement "tuyau" en anglais) désigne en informatique
    une suite d'étapes enchaînées, où la sortie de chaque étape alimente
    l'entrée de la suivante.

    Les 6 étapes du pipeline :
        1. Chargement du dataset CIFAR-10
        2. Encodage One-Hot des étiquettes (labels)
        3. Configuration de la Data Augmentation
        4. Construction de l'architecture CNN
        5. Entraînement du modèle
        6. Évaluation complète du modèle entraîné

    Retourne :
        model         : le modèle CNN entraîné (objet Keras)
        history       : historique d'entraînement (loss et accuracy par époque)
        test_accuracy : score d'accuracy final sur les données de test (flottant 0-1)
    """
    # Affichage d'un en-tête visuel dans le terminal
    print("=" * 65)
    print("   PROJET CNN — CLASSIFICATION CIFAR-10")
    print("=" * 65)

    # ── ÉTAPE 1 : Chargement des données ─────────────────────────────────────
    print("\n[ÉTAPE 1/6] Chargement du dataset CIFAR-10")

    # load_cifar10() télécharge automatiquement le dataset si besoin,
    # puis retourne 4 tableaux NumPy avec des pixels bruts (valeurs 0-255).
    X_train, X_test, y_train, y_test = load_cifar10()
    # X_train : tableau de forme (50000, 32, 32, 3) — 50 000 images d'entraînement
    # X_test  : tableau de forme (10000, 32, 32, 3) — 10 000 images de test
    # y_train : tableau de forme (50000, 1) — étiquettes d'entraînement (entiers 0-9)
    # y_test  : tableau de forme (10000, 1) — étiquettes de test      (entiers 0-9)

    show_sample_images(X_train, y_train, save=True)       # Aperçu visuel du dataset
    show_class_distribution(y_train, y_test, save=True)   # Histogramme de répartition

    # ── ÉTAPE 2 : Encodage One-Hot ───────────────────────────────────────────
    print("\n[ÉTAPE 2/6] Encodage One-Hot des étiquettes")

    # to_categorical() transforme chaque entier en vecteur binaire de taille 10.
    # Exemple : 3 (chat) → [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    # Ce format "One-Hot" (un seul bit à 1, les autres à 0) est obligatoire
    # pour la fonction de coût "categorical_crossentropy".
    y_train_enc = to_categorical(y_train, num_classes=NUM_CLASSES)  # forme : (50000, 10)
    y_test_enc  = to_categorical(y_test,  num_classes=NUM_CLASSES)  # forme : (10000, 10)

    # ── ÉTAPE 3 : Data Augmentation ──────────────────────────────────────────
    print("\n[ÉTAPE 3/6] Configuration de la Data Augmentation")

    # get_data_generators() crée deux flux de données TensorFlow optimisés.
    # Ces flux appliquent les transformations d'images (rotation, zoom, flip...)
    # uniquement sur le lot en cours de traitement → économie massive de RAM.
    train_gen, val_gen, steps, val_steps = get_data_generators(
        X_train, y_train_enc, X_test, y_test_enc, batch_size=BATCH_SIZE
    )
    # train_gen  : flux d'entraînement (avec augmentation aléatoire)
    # val_gen    : flux de validation  (normalisation uniquement, sans augmentation)
    # steps      : nb de lots par époque = 50000 / BATCH_SIZE = 781
    # val_steps  : nb de lots de validation = 10000 / BATCH_SIZE = 156

    # On conserve une copie brute des étiquettes de test AVANT l'encodage One-Hot,
    # car l'évaluation (classification_report) necessite les entiers originaux.
    y_test_raw = y_test.copy()

    gc.collect()  # Force Python à libérer la mémoire RAM non utilisée maintenant.
                  # Utile ici car les tableaux X_train/X_test sont très volumineux.

    # ── ÉTAPE 4 : Construction du modèle ─────────────────────────────────────
    print("\n[ÉTAPE 4/6] Construction de l'architecture CNN")

    model = build_cnn_model()    # Crée le graphe de l'architecture CNN
    print_model_summary(model)   # Affiche : nombre de couches, paramètres, formes
    model = compile_model(model) # Attache : optimiseur Adam, loss crossentropy, métrique accuracy

    # ── ÉTAPE 5 : Entraînement ───────────────────────────────────────────────
    print("\n[ÉTAPE 5/6] Entraînement du modèle")

    # train_model() lance model.fit() et retourne l'objet history.
    # history.history est un dictionnaire contenant les valeurs de loss et
    # accuracy pour chaque époque, sur les données d'entraînement ET de validation.
    history = train_model(model, train_gen, val_gen, steps, val_steps, epochs=EPOCHS)

    # ── ÉTAPE 6 : Évaluation ─────────────────────────────────────────────────
    print("\n[ÉTAPE 6/6] Évaluation complète du modèle")
    print("  → Normalisation de X_test pour l'évaluation finale...")

    # La normalisation convertit les valeurs de pixels de [0-255] vers [0.0-1.0].
    # .astype("float32") : conversion du type entier uint8 vers décimal float32,
    #                      nécessaire avant la division.
    # / 255.0            : chaque pixel est divisé par la valeur maximale (255).
    X_test_n = X_test.astype("float32") / 255.0  # "n" = normalized (normalisé)

    gc.collect()  # Libère la mémoire après conversion (X_test brut peut être libéré)

    # Génération de tous les rapports et graphiques d'évaluation
    plot_training_history(history)  # Courbes loss et accuracy époque par époque
    y_pred, test_accuracy = evaluate_model(model, X_test_n, y_test_raw, y_test_enc)
    # y_pred        : tableau des classes prédites (entiers 0-9)
    # test_accuracy : accuracy finale (ex: 0.8395 = 83.95%)

    plot_confusion_matrix(y_test_raw.flatten(), y_pred)
    # flatten() : convertit le tableau 2D de forme (N, 1) en tableau 1D (N,)
    # La matrice de confusion nécessite des tableaux 1D.

    show_prediction_samples(model, X_test_n, y_test_raw)  # Exemples visuels

    # Affichage du résumé final
    print("\n" + "=" * 65)
    print(f"  RÉSULTAT FINAL → Test Accuracy : {test_accuracy * 100:.2f}%")
    print(f"  Meilleur modèle sauvegardé     : {BEST_MODEL_PATH}")
    print("=" * 65)

    return model, history, test_accuracy


# ══════════════════════════════════════════════════════════════════════════════
# FONCTION : run_evaluate_only
# ══════════════════════════════════════════════════════════════════════════════
def run_evaluate_only():
    """
    Évalue un modèle déjà entraîné sans relancer l'entraînement.

    Utile quand :
    - L'entraînement a déjà été effectué et le fichier .keras existe sur le disque.
    - On veut recalculer les métriques ou regénérer les graphiques sans attendre.

    Le modèle est chargé depuis BEST_MODEL_PATH (défini dans config.py).
    Si ce fichier n'existe pas, le programme s'arrête avec un message d'erreur clair.
    """
    # Import local pour éviter de charger load_model au démarrage si non nécessaire
    from tensorflow.keras.models import load_model

    # Vérification préalable de l'existence du fichier modèle
    if not os.path.exists(BEST_MODEL_PATH):
        print(f"[ERREUR] Aucun modèle trouvé à : {BEST_MODEL_PATH}")
        print("  → Lancez d'abord l'entraînement : python main.py --mode train")
        sys.exit(1)  # sys.exit(1) : arrête le programme avec le code d'erreur 1
                     # (en convention Unix/Linux : 0 = succès, ≠ 0 = erreur)

    model = load_model(BEST_MODEL_PATH)  # Recharge le modèle sauvegardé

    # Rechargement du dataset complet pour obtenir X_test et y_test
    X_train, X_test, y_train, y_test = load_cifar10()

    print("Normalisation de X_test...")
    X_test_n = X_test.astype("float32") / 255.0  # Normalisation vers [0.0, 1.0]

    # Encodage One-Hot des étiquettes de test (requis par evaluate_model)
    y_test_enc = to_categorical(y_test, NUM_CLASSES)

    # Calcul des métriques et génération des graphiques
    y_pred, accuracy = evaluate_model(model, X_test_n, y_test, y_test_enc)
    plot_confusion_matrix(y_test.flatten(), y_pred)
    show_prediction_samples(model, X_test_n, y_test)
    print(f"\n  Test Accuracy : {accuracy * 100:.2f}%")


# ══════════════════════════════════════════════════════════════════════════════
# POINT D'ENTRÉE PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # Ce bloc ne s'exécute QUE si ce fichier est lancé directement avec Python.
    # Si main.py est importé depuis un autre fichier, ce bloc est ignoré.
    # C'est une convention Python fondamentale : if __name__ == "__main__"

    # Création du parseur d'arguments en ligne de commande
    # argparse lit automatiquement sys.argv (les arguments après "python main.py")
    parser = argparse.ArgumentParser(description="CNN CIFAR-10 — Projet de classification d'images")

    # Argument obligatoire --mode : détermine quelle action effectuer.
    # type=str    → la valeur est une chaîne de caractères
    # default     → valeur utilisée si --mode n'est pas fourni
    # choices     → seules ces 3 valeurs sont acceptées (erreur automatique sinon)
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "evaluate", "predict"],
        help="Mode d'exécution : 'train' pour entraîner, 'evaluate' pour évaluer, 'predict' pour prédire"
    )

    # Argument optionnel --image : chemin de l'image à classifier.
    # Utilisé uniquement en mode predict. Vaut None si non fourni.
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Chemin vers l'image à classifier (requis uniquement en mode predict)"
    )

    # Argument optionnel --model : permet d'utiliser un autre modèle que celui par défaut.
    parser.add_argument(
        "--model",
        type=str,
        default=BEST_MODEL_PATH,
        help="Chemin vers le fichier .keras du modèle à utiliser pour la prédiction"
    )

    # parse_args() lit les arguments fournis et les stocke dans l'objet args.
    # Exemple : "python main.py --mode predict --image photo.jpg"
    #           → args.mode = "predict", args.image = "photo.jpg", args.model = <défaut>
    args = parser.parse_args()

    # Sélection et lancement de la fonction correspondant au mode choisi
    if args.mode == "train":
        run_full_pipeline()           # Lance le pipeline complet d'entraînement

    elif args.mode == "evaluate":
        run_evaluate_only()           # Évalue le modèle existant sans réentraîner

    elif args.mode == "predict":
        if args.image is None:        # Vérification : --image est obligatoire en mode predict
            print("[ERREUR] Le mode predict nécessite --image <chemin_image>")
            sys.exit(1)
        predict_image(args.image, args.model)  # Classifie l'image fournie
