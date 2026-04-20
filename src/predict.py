"""
src/predict.py — Prédiction de la classe d'une image externe
=============================================================

RÔLE DE CE FICHIER :
    Ce module permet d'utiliser le modèle entraîné pour classifier
    N'IMPORTE QUELLE image fournie par l'utilisateur, hors dataset CIFAR-10.

    Contrairement à l'évaluation (evaluate.py) qui travaille sur le jeu de
    test CIFAR-10, ce module traite des images du monde réel (photos,
    téléchargements internet, captures d'écran...).

ÉTAPES DE LA PRÉDICTION :
    1. Charger le modèle sauvegardé depuis le disque (.keras)
    2. Lire l'image depuis le chemin fourni
    3. Prétraiter l'image pour la rendre compatible avec le CNN :
       - Convertir BGR → RGB (OpenCV lit en BGR, le modèle attend RGB)
       - Redimensionner à 32×32 pixels (taille attendue par le modèle)
       - Normaliser les pixels [0-255] → [0.0-1.0]
       - Ajouter une dimension de lot : (32,32,3) → (1,32,32,3)
    4. Lancer la prédiction → obtenir 10 probabilités (une par classe)
    5. Afficher la classe avec la probabilité la plus élevée
    6. Sauvegarder un graphique montrant l'image et les probabilités

LIMITATION IMPORTANTE À COMPRENDRE :
    Le modèle a été entraîné sur des PHOTOS RÉELLES en 32×32 pixels.
    Il peut se tromper sur :
    - Des dessins ou cliparts (structure visuelle très différente des photos)
    - Des images de très mauvaise qualité
    - Des images dont l'objet est atypique ou peu visible
    Ce comportement est NORMAL pour un CNN entraîné sur CIFAR-10.
"""

import os                                              # Gestion des chemins et fichiers
import numpy as np                                     # NumPy : manipulation de tableaux
import cv2                                             # OpenCV (Open Source Computer Vision)
                                                       # Bibliothèque de traitement d'images
import matplotlib.pyplot as plt                        # Création de graphiques
from tensorflow.keras.models import load_model         # Chargement d'un modèle Keras sauvegardé

from config import CLASS_NAMES, INPUT_SHAPE, BEST_MODEL_PATH, PLOTS_DIR
# CLASS_NAMES     : liste des noms des 10 classes
# INPUT_SHAPE     : dimensions attendues par le modèle (32, 32, 3)
# BEST_MODEL_PATH : chemin vers le fichier best_model.keras
# PLOTS_DIR       : dossier de sauvegarde des graphiques


def load_and_preprocess_image(image_path):
    """
    Charge une image depuis le disque et la prépare pour le CNN.

    Le CNN attend des images de forme exactement (1, 32, 32, 3) avec des
    valeurs de pixels entre 0.0 et 1.0. Cette fonction effectue toutes les
    conversions nécessaires depuis n'importe quelle image en entrée.

    ÉTAPES DÉTAILLÉES :
    ─────────────────────────────────────────────────────────────────────────
    1. Lecture de l'image avec OpenCV
       OpenCV gère la plupart des formats : JPEG, PNG, BMP, TIFF...
       ATTENTION : OpenCV lit les images en format BGR (Bleu-Vert-Rouge),
       alors que le modèle et matplotlib utilisent RGB (Rouge-Vert-Bleu).

    2. Conversion BGR → RGB
       Sans cette conversion, les couleurs de l'image seraient inversées
       (les rouges deviendraient bleus et vice versa) → prédictions erronées.

    3. Redimensionnement à 32×32 pixels
       Quelle que soit la taille originale (100×100, 1920×1080, 28×28...),
       l'image est réduite/agrandie à 32×32 pixels.
       Cette taille est imposée par l'architecture du CNN.

    4. Normalisation [0-255] → [0.0-1.0]
       On divise chaque valeur de pixel par 255.0.
       Le modèle a été entraîné avec des images normalisées → il faut respecter
       la même plage de valeurs lors de la prédiction.

    5. Ajout de la dimension de lot (batch)
       Le modèle attend TOUJOURS un "lot" d'images, même si c'est une seule.
       np.expand_dims() ajoute une dimension : (32, 32, 3) → (1, 32, 32, 3)
    ─────────────────────────────────────────────────────────────────────────

    Paramètre :
        image_path : chaîne de caractères — chemin absolu ou relatif de l'image

    Retourne :
        img_batch   : tableau NumPy de forme (1, 32, 32, 3) — image prête pour le CNN
        img_display : tableau NumPy RGB — image originale pour l'affichage
    """
    # Vérification de l'existence du fichier avant de tenter de le lire
    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"[ERREUR] L'image '{image_path}' n'existe pas sur le disque.\n"
            f"  → Vérifiez bien le chemin fourni."
        )

    # cv2.imread() : lit l'image en mémoire sous forme de tableau NumPy
    # Retourne None si le fichier est corrompu ou n'est pas une image valide
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(
            f"[ERREUR] Impossible de lire l'image : {image_path}\n"
            f"  → Conseil : évitez les accents et espaces dans le nom du fichier !"
        )

    # cv2.cvtColor() : conversion de l'espace de couleurs
    # cv2.COLOR_BGR2RGB : spécifie la conversion BGR (OpenCV) → RGB (standard)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Redimensionnement : n'importe quelle taille → exactement 32×32 pixels
    # INPUT_SHAPE = (32, 32, 3) → on récupère hauteur et largeur
    h, w = INPUT_SHAPE[0], INPUT_SHAPE[1]   # h = height (hauteur), w = width (largeur)
    # cv2.resize() attend (largeur, largeur) dans l'ordre (w, h)
    img_resized = cv2.resize(img_rgb, (w, h))

    # Normalisation : conversion du type entier uint8 [0-255] → décimal float32 [0.0-1.0]
    # astype("float32") : conversion du type de données pour permettre la division
    # / 255.0           : division par la valeur maximale d'un pixel (255)
    img_norm = img_resized.astype("float32") / 255.0

    # Ajout de la dimension de lot (batch dimension)
    # np.expand_dims() : insère une nouvelle dimension à l'indice spécifié
    # axis=0 : la nouvelle dimension est ajoutée au début du tableau
    # (32, 32, 3) → (1, 32, 32, 3)
    img_batch = np.expand_dims(img_norm, axis=0)

    return img_batch, img_rgb  # img_rgb est gardé pour l'affichage (non normalisé)


def predict_image(image_path, model_path=BEST_MODEL_PATH):
    """
    Prédit la classe d'une image et affiche les résultats en détail.

    Cette fonction orchestre toutes les étapes :
    chargement du modèle → prétraitement → prédiction → affichage → sauvegarde.

    Paramètres :
        image_path : chemin de l'image à classifier (absolu ou relatif)
        model_path : chemin du modèle .keras à utiliser
                     (par défaut : BEST_MODEL_PATH de config.py)

    Retourne :
        predicted_class : nom de la classe prédite (chaîne de caractères)
        confidence      : confiance du modèle exprimée en pourcentage (flottant)
    """
    # ── 1. Chargement du modèle ──────────────────────────────────────────────
    print(f"[INFO] Chargement du modèle depuis : {model_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"[ERREUR] Aucun modèle trouvé à : {model_path}\n"
            f"  → Lancez d'abord l'entraînement : python main.py --mode train"
        )
    # load_model() reconstruit le modèle complet depuis le fichier .keras
    # (architecture + poids + configuration de compilation)
    model = load_model(model_path)
    print("  → Modèle chargé avec succès")

    # ── 2. Prétraitement de l'image ──────────────────────────────────────────
    print(f"[INFO] Prétraitement de l'image : {image_path}")
    # Appel à la fonction définie au-dessus
    img_batch, img_display = load_and_preprocess_image(image_path)
    # img_batch   : image prête pour le CNN — forme (1, 32, 32, 3)
    # img_display : image RGB originale — sert uniquement à l'affichage

    # ── 3. Prédiction ────────────────────────────────────────────────────────
    # model.predict() : exécute le réseau de neurones sur img_batch
    # verbose=0 : silencieux (pas de barre de progression)
    # Retourne un tableau de forme (1, 10) : 10 probabilités pour la seule image
    # [0] : on sélectionne le premier (et unique) élément → tableau de 10 probabilités
    predictions = model.predict(img_batch, verbose=0)[0]

    # np.argmax() : retourne l'INDICE de la valeur maximale dans le tableau
    # C'est cet indice qui correspond à la classe prédite (0 à 9)
    predicted_idx   = np.argmax(predictions)             # Indice de la classe prédite
    predicted_class = CLASS_NAMES[predicted_idx]         # Nom de la classe prédite
    confidence      = predictions[predicted_idx] * 100   # Confiance en pourcentage

    # ── 4. Affichage des résultats en terminal ────────────────────────────────
    print("\n" + "=" * 55)
    print("  RÉSULTAT DE LA PRÉDICTION")
    print("=" * 55)
    print(f"  Classe prédite : {predicted_class.upper()}")
    print(f"  Confiance      : {confidence:.2f}%")
    print("=" * 55)

    # Affichage du Top 3 des classes les plus probables
    print("\n  Top 3 des probabilités :")
    # np.argsort() : retourne les indices triés par ordre croissant de probabilité
    # [-3:] : garde les 3 derniers indices (les 3 plus élevés)
    # [::-1] : inverse l'ordre → ordre décroissant (le plus probable en premier)
    top3_indices = np.argsort(predictions)[-3:][::-1]

    for rank, idx in enumerate(top3_indices, 1):  # enumerate(..., 1) commence à 1
        bar_len = int(predictions[idx] * 30)       # Longueur de la barre proportionnelle
        bar = "█" * bar_len + "░" * (30 - bar_len) # Barre visuelle : █ rempli, ░ vide
        print(f"  {rank}. {CLASS_NAMES[idx].ljust(12)} {bar}  {predictions[idx] * 100:.1f}%")
        # .ljust(12) : aligne le nom à gauche sur 12 caractères pour un affichage propre

    # ── 5. Sauvegarde du graphique ───────────────────────────────────────────
    # Figure avec 2 sous-graphiques : image originale + diagramme des probabilités
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"Prédiction : {predicted_class.upper()} ({confidence:.1f}%)",
        fontsize=14, fontweight="bold"
    )

    # Sous-graphique gauche : image originale
    axes[0].imshow(img_display)              # Affichage de l'image RGB originale
    axes[0].set_title("Image originale", fontsize=11)
    axes[0].axis("off")                      # Masquage des axes

    # Sous-graphique droit : diagramme à barres horizontales des probabilités
    colors = ["#2196F3"] * 10               # Bleu pour toutes les classes
    colors[predicted_idx] = "#4CAF50"       # Vert pour la classe prédite

    # Diagramme à barres horizontales (barh = bar horizontal)
    axes[1].barh(CLASS_NAMES, predictions * 100, color=colors)
    axes[1].set_xlabel("Probabilité (%)")
    axes[1].set_title("Probabilités par classe", fontsize=11)
    axes[1].axvline(x=50, color="red", linestyle="--", alpha=0.5, label="Seuil 50%")
    # axvline = ligne verticale (axis vertical line) à x=50%

    # Valeurs numériques affichées à côté de chaque barre
    for i, val in enumerate(predictions * 100):
        axes[1].text(val + 0.5, i, f"{val:.1f}%", va="center", fontsize=8)
        # val + 0.5 : légèrement à droite de l'extrémité de la barre
        # va="center" : va = vertical alignment (alignement vertical centré)

    plt.tight_layout()

    # Création du dossier de sauvegarde si nécessaire
    os.makedirs(PLOTS_DIR, exist_ok=True)
    save_path = os.path.join(PLOTS_DIR, "prediction_result.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\n  → Graphique sauvegardé : {save_path}")

    return predicted_class, confidence


if __name__ == "__main__":
    # Bloc de test rapide en ligne de commande
    # Usage : python src/predict.py data/sample_images/avion.jpg
    import sys
    if len(sys.argv) < 2:
        print("Usage : python src/predict.py <chemin_image>")
    else:
        predict_image(sys.argv[1])  # sys.argv[1] = premier argument fourni
