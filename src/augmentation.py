"""
src/augmentation.py — Augmentation des données via tf.keras.layers
====================================================================

RÔLE DE CE FICHIER :
    Ce module crée deux pipelines de données optimisés (tf.data.Dataset) :
    1. Le pipeline d'ENTRAÎNEMENT : applique des transformations aléatoires sur les images
       pour créer artificiellement plus de variété dans le dataset.
    2. Le pipeline de VALIDATION  : normalise les images sans les modifier.

QU'EST-CE QUE LA DATA AUGMENTATION ?
    Technique qui consiste à créer des VARIANTES ARTIFICIELLES des images
    existantes en appliquant des transformations aléatoires :
        → Retournement horizontal (miroir)
        → Légère rotation
        → Zoom avant/arrière
        → Décalage horizontal/vertical
    
    Objectif : donner l'impression au modèle qu'il voit plus d'images différentes,
    ce qui améliore sa capacité à généraliser sur de nouvelles images.

POURQUOI tf.data.Dataset (approche optimisée RAM) ?
    L'ancienne méthode appliquait les transformations sur TOUTES les images,
    en mémoire, avant l'entraînement → saturait la RAM (ArrayMemoryError).

    Avec tf.data.Dataset :
    → Les données restent en uint8 (entiers, format compact)
    → La normalisation et l'augmentation sont appliquées uniquement sur le
      lot courant (64 images), juste avant que le GPU/CPU en ait besoin
    → La consommation mémoire passe de plusieurs Go à quelques Mo !
"""

import tensorflow as tf                          # Framework principale de Deep Learning
from tensorflow.keras import Sequential          # Modèle séquentiel : couches empilées
from tensorflow.keras.layers import (
    RandomFlip,          # Couche de retournement aléatoire (miroir horizontal)
    RandomRotation,      # Couche de rotation aléatoire d'un petit angle
    RandomZoom,          # Couche de zoom aléatoire (zoom avant ou arrière)
    RandomTranslation,   # Couche de décalage aléatoire (translation)
    Rescaling            # Couche de normalisation des pixels [0-255] → [0.0-1.0]
)

from config import RANDOM_SEED  # Graine aléatoire pour la reproductibilité


def build_data_augmentation_layer():
    """
    Crée et retourne la couche séquentielle d'augmentation des données.

    Cette couche enchaîne successivement :
    1. Normalisation des pixels (obligatoire pour le réseau de neurones)
    2. Retournement horizontal aléatoire
    3. Légère rotation aléatoire
    4. Légère augmentation/réduction de taille aléatoire
    5. Léger décalage aléatoire

    Pourquoi les transformations sont-elles légères ?
        Les images CIFAR-10 sont très petites (32×32 pixels).
        Une transformation trop forte (rotation 90°, zoom 50%) déformerait
        trop l'image et rendrait la classe méconnaissable.

    Retourne :
        data_augmentation : objet Sequential Keras prêt à être utilisé
    """
    data_augmentation = Sequential([

        # ── 1. Normalisation ──────────────────────────────────────────────────
        # Rescaling (mise à l'échelle) : divise chaque valeur de pixel par 255.
        # Avant : pixels en valeurs entières [0, 255] (format brut uint8)
        # Après : pixels en valeurs décimales [0.0, 1.0] (format attendu par le CNN)
        # Le facteur 1./255 = 1/255 ≈ 0.00392
        Rescaling(1./255),

        # ── 2. Miroir horizontal aléatoire ───────────────────────────────────
        # RandomFlip (retournement aléatoire) :
        # → "horizontal" : avec une probabilité de 50%, l'image est retournée
        #   de gauche à droite (comme un miroir vertical).
        # → Un avion vu de gauche et le même avion vu de droite sont la même classe.
        # seed=RANDOM_SEED : graine pour la reproductibilité
        RandomFlip("horizontal", seed=RANDOM_SEED),

        # ── 3. Rotation aléatoire ─────────────────────────────────────────────
        # RandomRotation (rotation aléatoire) :
        # → factor=0.04 : la rotation est comprise entre -0.04*360° et +0.04*360°,
        #   soit environ ±15°. Légère, pour ne pas trop déformer l'image.
        # → fill_mode="nearest" : les zones créées par la rotation sont remplies
        #   avec les pixels voisins les plus proches (moins visible que du noir).
        RandomRotation(factor=0.04, fill_mode="nearest", seed=RANDOM_SEED),

        # ── 4. Zoom aléatoire ─────────────────────────────────────────────────
        # RandomZoom (zoom aléatoire) :
        # → height_factor=0.1 : zoom en hauteur entre -10% et +10%
        # → width_factor=0.1  : zoom en largeur entre -10% et +10%
        # Simule un objet légèrement plus proche ou plus loin de la caméra.
        RandomZoom(height_factor=0.1, width_factor=0.1, fill_mode="nearest", seed=RANDOM_SEED),

        # ── 5. Translation aléatoire ──────────────────────────────────────────
        # RandomTranslation (décalage / translation aléatoire) :
        # → height_factor=0.1 : décalage vertical entre -10% et +10% de la hauteur
        # → width_factor=0.1  : décalage horizontal entre -10% et +10% de la largeur
        # Simule un objet légèrement décalé dans le champ de la caméra.
        RandomTranslation(height_factor=0.1, width_factor=0.1, fill_mode="nearest", seed=RANDOM_SEED),

    ], name="data_augmentation_pipeline")  # Nom de la couche pour identification

    return data_augmentation


def get_data_generators(X_train, y_train, X_test, y_test, batch_size=64):
    """
    Crée deux générateurs de données ultra performants via tf.data.Dataset.

    Un "générateur" (ou "flux de données") est un objet qui fournit des lots
    d'images un par un, à la demande, au lieu de tout charger en mémoire.
    C'est fondamentalement plus économe en RAM.

    Paramètres :
        X_train    : tableau NumPy (50000, 32, 32, 3) — images d'entraînement (brutes uint8)
        y_train    : tableau NumPy (50000, 10) — étiquettes One-Hot d'entraînement
        X_test     : tableau NumPy (10000, 32, 32, 3) — images de test (brutes uint8)
        y_test     : tableau NumPy (10000, 10) — étiquettes One-Hot de test
        batch_size : entier — nombre d'images par lot (défaut : 64)

    Retourne :
        train_dataset    : flux tf.data pour l'entraînement (avec augmentation)
        val_dataset      : flux tf.data pour la validation  (normalisation seule)
        steps_per_epoch  : nombre de lots par époque d'entraînement
        validation_steps : nombre de lots par époque de validation
    """

    # ── 1. Création des couches de transformation ─────────────────────────────
    # Couche d'augmentation complète pour l'entraînement
    data_augmentation = build_data_augmentation_layer()

    # Pour la validation, on normalise UNIQUEMENT les pixels (pas d'augmentation).
    # Les données de validation doivent rester fixes pour mesurer les performances
    # de façon cohérente d'une époque à l'autre.
    val_preprocessing = Sequential([
        Rescaling(1./255)   # Normalisation : [0-255] → [0.0-1.0]
    ], name="val_preprocessing")   # "val" = validation


    # ── 2. Création des flux tf.data.Dataset ──────────────────────────────────
    # from_tensor_slices() : convertit des tableaux NumPy en flux de données TensorFlow.
    # L'argument est un tuple (images, étiquettes) : chaque élément du flux est
    # une paire (image_i, étiquette_i).
    train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    val_dataset   = tf.data.Dataset.from_tensor_slices((X_test,  y_test))


    # ── 3. Application asynchrone des transformations ─────────────────────────
    # Chaque méthode enchaînée (.shuffle, .batch, .map, .prefetch) ajoute une
    # étape de transformation au flux sans l'exécuter immédiatement (lazy evaluation).

    train_dataset = (
        train_dataset

        # .shuffle() : mélange les données aléatoirement avant chaque époque.
        # buffer_size=10000 : maintient un buffer (tampon) de 10 000 images
        # dans lequel on pioche aléatoirement. Plus le buffer est grand, plus
        # le mélange est aléatoire (mais consomme plus de RAM).
        .shuffle(buffer_size=10000, seed=RANDOM_SEED)

        # .batch() : regroupe les images individuelles en lots de batch_size images.
        # Après .batch(), chaque élément du flux est un lot : (64 images, 64 étiquettes)
        .batch(batch_size)

        # .map() : applique une fonction à chaque lot.
        # lambda x, y : fonction anonyme qui prend un lot (x=images, y=étiquettes)
        # et retourne les images transformées par data_augmentation.
        # training=True : active les couches aléatoires (RandomFlip, etc.)
        # num_parallel_calls=tf.data.AUTOTUNE : TensorFlow détermine automatiquement
        # le nombre de threads CPU à utiliser en parallèle pour accélérer le traitement.
        .map(
            lambda x, y: (data_augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE
        )

        # .prefetch() : pendant que le GPU/CPU entraîne le réseau sur un lot,
        # TensorFlow prépare en parallèle le lot SUIVANT.
        # AUTOTUNE : TensorFlow gère automatiquement le nombre de lots à précharger.
        # → Élimine les temps d'attente entre les lots → entraînement plus rapide.
        .prefetch(tf.data.AUTOTUNE)
    )

    # Pipeline de validation : plus simple (pas de mélange ni d'augmentation)
    val_dataset = (
        val_dataset
        .batch(batch_size)         # Regroupement en lots
        .map(
            lambda x, y: (val_preprocessing(x, training=False), y),
            # training=False : désactive les couches aléatoires
            num_parallel_calls=tf.data.AUTOTUNE
        )
        .prefetch(tf.data.AUTOTUNE)
    )

    # ── 4. Calcul des steps ───────────────────────────────────────────────────
    # steps_per_epoch (pas par époque) :
    #   Nombre de lots à traiter pour que le modèle ait vu toutes les images
    #   une fois. Avec 50 000 images et des lots de 64 : 50000 // 64 = 781 lots.
    steps_per_epoch  = len(X_train) // batch_size   # "//" = division entière (sans reste)

    # validation_steps (pas de validation) :
    #   Même calcul pour les données de validation.
    #   Avec 10 000 images et des lots de 64 : 10000 // 64 = 156 lots.
    validation_steps = len(X_test) // batch_size

    print(f"[INFO] Pipeline Data Augmentation tf.data configuré :")
    print(f"  → Taille dataset entraînement : {len(X_train)} images")
    print(f"  → Batch size                  : {batch_size}")
    print(f"  → Steps par époque            : {steps_per_epoch}")
    print(f"  → RAM hautement optimisée (streaming par lot) !")

    return train_dataset, val_dataset, steps_per_epoch, validation_steps
