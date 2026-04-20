"""
src/model.py — Architecture du réseau de neurones convolutif (CNN)
===================================================================

RÔLE DE CE FICHIER :
    Ce module définit l'ARCHITECTURE du CNN : la structure du réseau,
    le nombre et le type de couches, leurs paramètres.

    L'architecture est un choix de conception fondamental — elle détermine
    la capacité du modèle à apprendre des représentations complexes.

QU'EST-CE QU'UN CNN (Convolutional Neural Network) ?
    Un Réseau de Neurones Convolutif est un type de réseau spécialisé
    dans le traitement d'images. Son idée clé :
    → Au lieu d'analyser chaque pixel séparément (comme un réseau dense),
      il applique des FILTRES (fenêtres glissantes) pour détecter
      automatiquement des motifs visuels : bords, formes, textures, objets.
    → Les premières couches détectent des éléments simples (bords).
    → Les couches profondes détectent des éléments complexes (formes, objets).

STRUCTURE GÉNÉRALE DU CNN CONSTRUIT :
    ┌─────────────────────────────────────────────────────────────┐
    │  Entrée : image 32×32×3 (hauteur × largeur × canaux RGB)   │
    ├─────────────────────────────────────────────────────────────┤
    │  BLOC 1 : Conv2D(32) → BN → Conv2D(32) → BN               │
    │           → MaxPooling2D → Dropout(0.25)                    │
    ├─────────────────────────────────────────────────────────────┤
    │  BLOC 2 : Conv2D(64) → BN → Conv2D(64) → BN               │
    │           → MaxPooling2D → Dropout(0.30)                    │
    ├─────────────────────────────────────────────────────────────┤
    │  BLOC 3 : Conv2D(128) → BN → Conv2D(128) → BN             │
    │           → MaxPooling2D → Dropout(0.40)                    │
    ├─────────────────────────────────────────────────────────────┤
    │  Flatten → Dense(512) → BN → Dropout(0.50)                │
    │          → Dense(256) → BN → Dropout(0.50)                │
    ├─────────────────────────────────────────────────────────────┤
    │  Sortie : Dense(10, activation=softmax)                     │
    │  → 10 probabilités (une par classe CIFAR-10)               │
    └─────────────────────────────────────────────────────────────┘
"""

from tensorflow.keras import Sequential  # Architecture séquentielle : couches empilées
from tensorflow.keras.layers import (
    Conv2D,             # Couche convolutive 2D : cœur du CNN, détecte des motifs
    MaxPooling2D,       # Couche de pooling : réduit les dimensions spatiales
    Flatten,            # Couche d'aplatissement : 3D → 1D pour les couches denses
    Dense,              # Couche entièrement connectée (fully connected)
    Dropout,            # Couche de régularisation : désactive des neurones aléatoirement
    BatchNormalization, # Couche de normalisation par lots : stabilise l'apprentissage
    Input               # Couche d'entrée : déclare la forme des données attendues
)
from tensorflow.keras.regularizers import l2  # Régulariseur L2 : pénalise les grands poids

from config import INPUT_SHAPE, NUM_CLASSES  # Dimensions d'entrée et nombre de classes


def build_cnn_model():
    """
    Construit et retourne le modèle CNN complet.

    Le modèle est de type Sequential (séquentiel), ce qui signifie que les
    couches sont empilées les unes après les autres dans un ordre linéaire,
    chaque couche recevant la sortie de la précédente.

    EXPLICATION DÉTAILLÉE DE CHAQUE TYPE DE COUCHE :
    ─────────────────────────────────────────────────────────────────────────

    ► Conv2D(filters, kernel_size, activation, padding, kernel_regularizer)
        LA COUCHE FONDAMENTALE DU CNN.
        Elle applique des "filtres" (petites matrices de poids appris) sur l'image.
        Chaque filtre glisse sur l'image et calcule un produit scalaire local
        pour détecter un motif spécifique.

        - filters      : nombre de filtres différents = nombre de motifs cherchés
                         (32 → 32 motifs différents, ex: bords verticaux, horizontaux...)
        - kernel_size=3 : taille du filtre = fenêtre 3×3 pixels
        - activation='relu' : Rectified Linear Unit = max(0, x)
                              Élimine les valeurs négatives → non-linéarité essentielle
        - padding='same' : ajoute des zéros autour de l'image pour que la sortie
                           ait les mêmes dimensions que l'entrée (32×32 → 32×32)
        - kernel_regularizer=l2(0.001) : pénalise les poids trop grands (régularisation)

    ► BatchNormalization() — Normalisation par lots
        Normalise les activations de la couche précédente pour chaque lot.
        Avantages :
        → Stabilise et accélère l'entraînement
        → Réduit la sensibilité au taux d'apprentissage initial
        → Agit comme une légère régularisation
        → Permet d'utiliser des taux d'apprentissage plus élevés

    ► MaxPooling2D(pool_size=2) — Mise en commun maximale
        Réduit les dimensions spatiales de moitié (32×32 → 16×16).
        Pour chaque fenêtre 2×2 de l'image, conserve uniquement la valeur maximale.
        Avantages :
        → Réduit le nombre de paramètres → calcul plus rapide
        → Rend le réseau invariant aux petites translations (l'objet peut être
          légèrement décalé, la détection reste correcte)
        → Réduit le surapprentissage (overfitting)

    ► Dropout(rate) — Abandon aléatoire
        Désactive ALÉATOIREMENT rate% des neurones à chaque étape d'entraînement.
        Exemple : Dropout(0.25) → 25% des neurones sont mis à zéro,
        choisis différemment à chaque lot.
        → Force le réseau à ne pas dépendre d'un seul neurone
        → Réduit fortement le surapprentissage
        → Pendant la prédiction (inference), tous les neurones sont actifs
          avec des poids réduits proportionnellement (géré automatiquement)

    ► Flatten() — Aplatissement
        Transforme un volume 3D (hauteur × largeur × canaux) en vecteur 1D.
        Exemple : 4×4×128 = 2048 valeurs → tableau 1D de 2048 neurones.
        Passage obligatoire entre les couches convolutives et les couches denses.

    ► Dense(units, activation) — Couche entièrement connectée
        Chaque neurone de cette couche est connecté à TOUS les neurones de la
        couche précédente (d'où "entièrement connectée" / "fully connected").
        C'est ici que le réseau "raisonne" sur les features extraites.
        - Dense(512, 'relu') : 512 neurones pour analyser les features
        - Dense(10, 'softmax') : 10 neurones de sortie (un par classe)
          softmax : garantit que les 10 valeurs sont des probabilités (somme = 1.0)

    ► Régularisation L2 (l2(0.001)) :
        Ajoute une pénalité à la fonction de coût proportionnelle au carré
        des poids. Pousse les poids à rester petits → moins de surapprentissage.

    Retourne :
        model : objet Sequential Keras, architecture définie mais non compilée
    """
    model = Sequential([
        # ── Couche d'entrée ───────────────────────────────────────────────────
        # Déclare la forme des données d'entrée : images 32×32 avec 3 canaux RGB.
        # Cette couche ne fait aucun calcul, elle informe simplement Keras.
        Input(shape=INPUT_SHAPE),   # INPUT_SHAPE = (32, 32, 3)

        # ══════════════════════════════════════════════════════════════════════
        # BLOC CONVOLUTIF 1 — Extraction de features basiques
        # Taille des images en entrée : 32×32
        # Ce bloc détecte des features de bas niveau : bords, contrastes, couleurs.
        # On utilise 32 filtres : le réseau apprend 32 types de motifs simples.
        # ══════════════════════════════════════════════════════════════════════
        Conv2D(32, kernel_size=3, activation="relu", padding="same",
               kernel_regularizer=l2(0.001)),
        # Sortie : 32×32 feature maps, 32 filtres

        BatchNormalization(),
        # Normalise les 32 feature maps pour stabiliser l'apprentissage

        Conv2D(32, kernel_size=3, activation="relu", padding="same",
               kernel_regularizer=l2(0.001)),
        # Deuxième convolution : affine la détection de features basiques

        BatchNormalization(),

        MaxPooling2D(pool_size=2),
        # Réduit les dimensions : 32×32 → 16×16 (divise par 2 en hauteur et largeur)

        Dropout(0.25),
        # Désactive 25% des neurones aléatoirement → prévention du surapprentissage


        # ══════════════════════════════════════════════════════════════════════
        # BLOC CONVOLUTIF 2 — Extraction de features intermédiaires
        # Taille des images en entrée : 16×16
        # Ce bloc détecte des features de niveau moyen : formes, textures complexes.
        # On double les filtres à 64 : le réseau apprend des combinaisons de motifs.
        # ══════════════════════════════════════════════════════════════════════
        Conv2D(64, kernel_size=3, activation="relu", padding="same",
               kernel_regularizer=l2(0.001)),
        # Sortie : 16×16 feature maps, 64 filtres

        BatchNormalization(),

        Conv2D(64, kernel_size=3, activation="relu", padding="same",
               kernel_regularizer=l2(0.001)),

        BatchNormalization(),

        MaxPooling2D(pool_size=2),  # 16×16 → 8×8

        Dropout(0.30),   # On augmente légèrement le dropout (plus de paramètres)


        # ══════════════════════════════════════════════════════════════════════
        # BLOC CONVOLUTIF 3 — Extraction de features complexes
        # Taille des images en entrée : 8×8
        # Ce bloc détecte des features de haut niveau : parties d'objets,
        # structures abstraites comme "aile d'avion", "oreille de chat"...
        # On double encore les filtres à 128.
        # ══════════════════════════════════════════════════════════════════════
        Conv2D(128, kernel_size=3, activation="relu", padding="same",
               kernel_regularizer=l2(0.001)),
        # Sortie : 8×8 feature maps, 128 filtres

        BatchNormalization(),

        Conv2D(128, kernel_size=3, activation="relu", padding="same",
               kernel_regularizer=l2(0.001)),

        BatchNormalization(),

        MaxPooling2D(pool_size=2),  # 8×8 → 4×4

        Dropout(0.40),   # Dropout plus élevé car beaucoup plus de paramètres


        # ══════════════════════════════════════════════════════════════════════
        # TÊTE DE CLASSIFICATION — Décision finale
        # On quitte les couches convolutives et on passe aux couches denses.
        # ══════════════════════════════════════════════════════════════════════
        Flatten(),
        # Transforme le volume 4×4×128 en un vecteur 1D de 2048 valeurs.
        # 4 × 4 × 128 = 2 048 neurones → entrée de la première couche Dense.

        Dense(512, activation="relu", kernel_regularizer=l2(0.001)),
        # 512 neurones : raisonnement complexe sur les 2048 features extraites
        BatchNormalization(),
        Dropout(0.50),   # Dropout fort (50%) sur les couches denses : très efficace

        Dense(256, activation="relu", kernel_regularizer=l2(0.001)),
        # 256 neurones : affinage de la décision
        BatchNormalization(),
        Dropout(0.50),

        # ── Couche de sortie ──────────────────────────────────────────────────
        # 10 neurones : un par classe CIFAR-10.
        # activation="softmax" : convertit les scores bruts en probabilités.
        # La somme des 10 sorties = exactement 1.0.
        # Exemple de sortie : [0.01, 0.02, 0.01, 0.86, ...] → classe 3 (chat) à 86%
        Dense(NUM_CLASSES, activation="softmax"),
    ])

    return model


def print_model_summary(model):
    """
    Affiche dans le terminal un résumé détaillé de l'architecture du modèle.

    Le résumé montre pour chaque couche :
    - Son type (Conv2D, Dense, Dropout...)
    - La forme de la sortie (output shape)
    - Le nombre de paramètres (poids à apprendre)

    Paramètre :
        model : le modèle Keras construit par build_cnn_model()
    """
    print("\n" + "=" * 65)
    print("  ARCHITECTURE DU MODÈLE CNN")
    print("=" * 65)
    model.summary()  # Affiche le tableau récapitulatif de l'architecture

    # count_params() : retourne le nombre total de paramètres (poids apprenables)
    total_params = model.count_params()
    print(f"\n  Total paramètres         : {total_params:,}")
    # :, → format avec séparateur de milliers pour la lisibilité (ex: 1,234,567)

    # Calcul des paramètres entraînables uniquement (certains peuvent être gelés)
    # trainable_variables : liste de toutes les variables dont les poids sont mis à jour
    # .numpy().size : convertit chaque variable en tableau NumPy et compte ses éléments
    print(f"  Paramètres entraînables : {sum([p.numpy().size for p in model.trainable_variables]):,}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    # Bloc de test rapide : lance ce fichier seul pour afficher l'architecture
    # Usage : python src/model.py
    model = build_cnn_model()
    print_model_summary(model)
