"""
src/data_loader.py — Chargement et visualisation du dataset CIFAR-10
======================================================================

RÔLE DE CE FICHIER :
    Ce module s'occupe exclusivement du chargement des données et de leur
    visualisation initiale. Il applique le principe de "Séparation des
    Responsabilités" (SoC) : chaque fichier a une tâche précise.

QU'EST-CE QUE CIFAR-10 ?
    CIFAR = Canadian Institute For Advanced Research.
    CIFAR-10 est un benchmark (référence) classique en vision par ordinateur.
    Créé par Alex Krizhevsky & Geoff Hinton en 2009.

    Contenu :
    → 60 000 images couleur de 32×32 pixels
    → 10 classes d'objets (avion, voiture, oiseau, chat, cerf, chien,
      grenouille, cheval, bateau, camion)
    → 50 000 images d'entraînement + 10 000 images de test
    → Dataset équilibré : exactement 6 000 images par classe
    → Keras télécharge automatiquement le dataset au premier appel
      (~170 Mo, stocké dans ~/.keras/datasets/)
"""

import os                                           # Gestion des chemins et dossiers
import numpy as np                                  # NumPy : calcul sur tableaux
import matplotlib.pyplot as plt                     # Création de graphiques
import matplotlib.gridspec as gridspec             # Mise en page fine des graphiques
from tensorflow.keras.datasets import cifar10      # Accès au dataset CIFAR-10 via Keras

from config import CLASS_NAMES, PLOTS_DIR, RANDOM_SEED
# CLASS_NAMES : liste des noms des 10 classes dans l'ordre des indices
# PLOTS_DIR   : chemin du dossier de sauvegarde des graphiques
# RANDOM_SEED : graine pour la reproductibilité du tirage aléatoire


def load_cifar10():
    """
    Charge le dataset CIFAR-10 et retourne les 4 tableaux de données.

    Au premier appel, Keras télécharge automatiquement les données depuis
    internet (~170 Mo) et les stocke localement dans ~/.keras/datasets/.
    Les appels suivants utilisent le cache local (bien plus rapide).

    Retourne :
        X_train : tableau NumPy de forme (50000, 32, 32, 3)
                  50 000 images d'entraînement.
                  Chaque image = tableau 3D de 32×32 pixels en RGB
                  Valeurs entières dans [0, 255] (format uint8 brut)

        X_test  : tableau NumPy de forme (10000, 32, 32, 3)
                  10 000 images de test (jamais vues pendant l'entraînement)

        y_train : tableau NumPy de forme (50000, 1)
                  Étiquettes d'entraînement : entiers de 0 à 9
                  L'indice correspond à la position dans CLASS_NAMES

        y_test  : tableau NumPy de forme (10000, 1)
                  Étiquettes de test : entiers de 0 à 9
    """
    print("[INFO] Chargement du dataset CIFAR-10...")

    # cifar10.load_data() retourne un tuple de 2 tuples :
    # ((X_train, y_train), (X_test, y_test))
    (X_train, y_train), (X_test, y_test) = cifar10.load_data()

    # Affichage des informations sur les données chargées
    print(f"  → Images d'entraînement : {X_train.shape}  (Nbre images, hauteur, largeur, canaux RGB)")
    print(f"  → Images de test        : {X_test.shape}")
    print(f"  → Étiquettes entraîn.   : {y_train.shape}")
    print(f"  → Étiquettes test       : {y_test.shape}")
    print(f"  → Valeurs de pixels     : [{X_train.min()} – {X_train.max()}]  (uint8 brut)")
    # uint8 = "unsigned 8-bit integer" = entier non signé sur 8 bits → valeurs 0 à 255

    return X_train, X_test, y_train, y_test


def show_sample_images(X_train, y_train, num_samples=10, save=True):
    """
    Affiche et sauvegarde une grille d'images représentatives de chaque classe.

    La grille affiche num_samples images choisies aléatoirement pour chacune
    des 10 classes, soit 10 × num_samples images au total.
    Permet de vérifier visuellement que le dataset est bien chargé.

    Paramètres :
        X_train     : tableau d'images d'entraînement (50000, 32, 32, 3)
        y_train     : tableau d'étiquettes (50000, 1) — entiers 0-9
        num_samples : nombre d'images à afficher par classe (défaut : 10)
        save        : si True, sauvegarde le graphique dans PLOTS_DIR
    """
    # Fixation de la graine aléatoire pour que la sélection soit reproductible
    np.random.seed(RANDOM_SEED)

    # Création de la figure principale
    # figsize=(15, 10) : largeur 15 pouces, hauteur 10 pouces
    fig = plt.figure(figsize=(15, 10))
    fig.suptitle("Exemples du dataset CIFAR-10", fontsize=16, fontweight="bold")
    # suptitle = "super title" = titre global de toute la figure

    # Boucle sur les 10 classes (indices 0 à 9)
    for class_idx in range(10):
        # np.where() : retourne les indices où la condition est vraie
        # y_train.flatten() : convertit (50000, 1) en (50000,) pour la comparaison
        indices = np.where(y_train.flatten() == class_idx)[0]
        # indices : tableau des positions de toutes les images de la classe class_idx

        # np.random.choice() : tire num_samples indices au hasard, sans remise
        # replace=False : chaque image ne peut être choisie qu'une seule fois
        chosen = np.random.choice(indices, num_samples, replace=False)

        # Affichage de chaque image sélectionnée
        for col, img_idx in enumerate(chosen):
            # Création d'un sous-graphique à la position (ligne, colonne)
            # 10 lignes (une par classe), num_samples colonnes
            ax = fig.add_subplot(10, num_samples, class_idx * num_samples + col + 1)
            ax.imshow(X_train[img_idx])   # Affichage de l'image en couleur
            ax.axis("off")                # Masquage des axes (ticks et labels)

            if col == 0:
                # Affichage du nom de la classe à gauche de la première colonne
                ax.set_ylabel(
                    CLASS_NAMES[class_idx],
                    fontsize=9,
                    rotation=0,   # Texte horizontal
                    ha="right",   # ha = horizontal alignment (alignement horizontal)
                    va="center"   # va = vertical alignment   (alignement vertical)
                )

    plt.tight_layout()  # Ajuste automatiquement les espaces entre les sous-graphiques

    if save:
        # Création du dossier si inexistant
        os.makedirs(PLOTS_DIR, exist_ok=True)
        path = os.path.join(PLOTS_DIR, "sample_images.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        # dpi=150 : résolution de l'image (dots per inch = points par pouce)
        # bbox_inches="tight" : supprime les marges blanches inutiles
        print(f"  → Grille d'images sauvegardée : {path}")

    plt.show()  # Affiche dans une fenêtre (si disponible) ou est ignoré avec "Agg"


def show_class_distribution(y_train, y_test, save=True):
    """
    Affiche et sauvegarde un diagramme de la répartition des classes.

    Ce graphique est essentiel pour vérifier que le dataset est ÉQUILIBRÉ,
    c'est-à-dire que chaque classe a approximativement le même nombre d'images.

    POURQUOI L'ÉQUILIBRE EST-IL IMPORTANT ?
        Un dataset déséquilibré (ex: 9000 avions et 100 chats) biaiserait
        l'entraînement : le modèle apprendrait à tout prédire comme "avion"
        pour obtenir une bonne accuracy, sans vraiment apprendre.
        CIFAR-10 est équilibré : exactement 5000 images/classe en entraînement
        et 1000 images/classe en test.

    Paramètres :
        y_train : étiquettes d'entraînement (50000, 1)
        y_test  : étiquettes de test (10000, 1)
        save    : si True, sauvegarde le graphique dans PLOTS_DIR
    """
    # Création d'une figure avec 2 sous-graphiques côte à côte
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # plt.subplots(1, 2) : 1 ligne, 2 colonnes de graphiques
    fig.suptitle("Distribution des classes dans CIFAR-10", fontsize=14, fontweight="bold")

    # zip() : itère simultanément sur les 3 listes en parallèle
    for ax, labels, title in zip(
        axes,
        [y_train, y_test],
        ["Entraînement (50 000 images)", "Test (10 000 images)"]
    ):
        # Comptage du nombre d'images pour chaque classe (indices 0 à 9)
        counts = [np.sum(labels == i) for i in range(10)]
        # np.sum(labels == i) : compte le nombre de fois où l'étiquette vaut i

        # Création du diagramme en barres
        # plt.cm.tab10.colors : palette de 10 couleurs distinctes (une par classe)
        bars = ax.bar(CLASS_NAMES, counts, color=plt.cm.tab10.colors)

        ax.set_title(title)
        ax.set_xlabel("Classe")           # Axe X : noms des classes
        ax.set_ylabel("Nombre d'images")  # Axe Y : compte
        ax.tick_params(axis="x", rotation=45)  # Rotation des labels X pour la lisibilité

        # Ajout du nombre exact au-dessus de chaque barre
        for bar, count in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,  # Position X : centre de la barre
                bar.get_height() + 50,               # Position Y : légèrement au-dessus
                str(count),                          # Texte affiché : le nombre
                ha="center", va="bottom", fontsize=8
            )

    plt.tight_layout()

    if save:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        path = os.path.join(PLOTS_DIR, "class_distribution.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  → Distribution des classes sauvegardée : {path}")

    plt.show()


if __name__ == "__main__":
    # Bloc de test rapide : exécution directe pour vérifier le chargement
    # Usage : python src/data_loader.py
    X_train, X_test, y_train, y_test = load_cifar10()
    show_sample_images(X_train, y_train)
    show_class_distribution(y_train, y_test)
