"""
src/evaluate.py — Évaluation complète du modèle entraîné
=========================================================

RÔLE DE CE FICHIER :
    Après l'entraînement, ce module mesure les performances RÉELLES du modèle
    sur des données qu'il n'a JAMAIS vues : le jeu de test.

    Ce module génère 4 types d'analyses :
    1. Courbes d'apprentissage     : évolution loss et accuracy époque par époque
    2. Rapport de classification   : métriques détaillées par classe
    3. Matrice de confusion        : tableau croisé des erreurs et réussites
    4. Exemples de prédiction      : images avec vraie/prédite classe colorées

POURQUOI ÉVALUER SUR UN JEU DE TEST SÉPARÉ ?
    Le modèle s'est entraîné sur X_train et a optimisé ses poids pour ces images.
    Tester sur X_train ne mesurerait pas la vraie performance (il "connaît" ces images).
    X_test est complètement mis de côté pendant l'entraînement → mesure objective.

MÉTRIQUES UTILISÉES :
    • Accuracy       : % de prédictions correctes sur tout le jeu
    • Loss           : valeur de la fonction de coût (plus bas = meilleur)
    • Precision      : sur tout ce qu'on a prédit "chat", combien étaient vrais chats ?
    • Recall         : sur tous les vrais chats, combien a-t-on correctement détectés ?
    • F1-score       : moyenne harmonique de precision et recall
    • Matrice de confusion : tableau N×N permettant de voir QUELLES classes
                             sont confondues entre elles
"""

import os                                  # Gestion des chemins et dossiers

import numpy as np                         # NumPy : calcul numérique
import matplotlib.pyplot as plt            # Création de graphiques
import seaborn as sns                      # Seaborn : graphiques statistiques avancés
from sklearn.metrics import (
    classification_report,  # Calcule precision, recall, f1-score par classe
    confusion_matrix         # Calcule la matrice de confusion
)

from config import CLASS_NAMES, PLOTS_DIR, CONFUSION_MATRIX_DIR
# CLASS_NAMES         : noms des 10 classes dans l'ordre des indices
# PLOTS_DIR           : dossier de sauvegarde des graphiques généraux
# CONFUSION_MATRIX_DIR: dossier de sauvegarde de la matrice de confusion


def plot_training_history(history, save=True):
    """
    Génère et sauvegarde les courbes d'apprentissage du modèle.

    Ces courbes montrent l'évolution des métriques ÉPOQUE PAR ÉPOQUE,
    ce qui permet de diagnostiquer la qualité de l'entraînement.

    COMMENT LIRE CES COURBES ?
    ─────────────────────────────────────────────────────────────────────────
    • train_loss descend + val_loss descend     → ✅ Bon apprentissage
    • train_loss descend + val_loss remonte     → ⚠️ Surapprentissage (overfitting)
      (le modèle mémorise au lieu d'apprendre)
    • Les deux courbes restent élevées          → ⚠️ Sous-apprentissage (underfitting)
      (le modèle n'est pas assez complexe)
    • val_loss ≈ train_loss sur toute la durée → ✅ Bonne généralisation
    ─────────────────────────────────────────────────────────────────────────

    Paramètres :
        history : objet History retourné par model.fit()
                  Contient history.history, dictionnaire avec les listes :
                  ['loss', 'val_loss', 'accuracy', 'val_accuracy']
        save    : si True, sauvegarde le graphique au format PNG
    """
    # Nombre réel d'époques effectuées (peut être < EPOCHS si EarlyStopping a déclenché)
    epochs_ran = len(history.history["loss"])

    # Création d'une figure avec 2 sous-graphiques côte à côte
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Courbes d'apprentissage ({epochs_ran} époques)", fontsize=14, fontweight="bold")

    # ── Sous-graphique gauche : Courbe de perte (Loss) ────────────────────────
    axes[0].plot(
        history.history["loss"],      # loss = perte sur les données d'entraînement
        label="Train Loss",           # Légende affiché dans le graphique
        linewidth=2                   # Épaisseur de la ligne
    )
    axes[0].plot(
        history.history["val_loss"],  # val_loss = perte sur les données de validation
        label="Validation Loss",
        linewidth=2,
        linestyle="--"                # Ligne pointillée pour différencier visuellement
    )
    axes[0].set_title("Perte (Loss)")
    axes[0].set_xlabel("Époque")                          # Label axe X
    axes[0].set_ylabel("Loss (Categorical Crossentropy)") # Label axe Y
    axes[0].legend()                                       # Affiche la légende
    axes[0].grid(True, alpha=0.3)  # Grille légèrement transparente (alpha=opacité)

    # ── Sous-graphique droit : Courbe de précision (Accuracy) ─────────────────
    axes[1].plot(
        history.history["accuracy"],      # accuracy = précision sur entraînement
        label="Train Accuracy",
        linewidth=2
    )
    axes[1].plot(
        history.history["val_accuracy"],  # val_accuracy = précision sur validation
        label="Validation Accuracy",
        linewidth=2,
        linestyle="--"
    )
    # Ligne de référence horizontale à 90% pour visualiser l'objectif
    axes[1].axhline(y=0.90, color="red", linestyle=":", alpha=0.7, label="Objectif 90%")
    axes[1].set_title("Précision (Accuracy)")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim([0, 1])  # Fixe les limites de l'axe Y entre 0 et 1 (0% à 100%)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()  # Évite le chevauchement des sous-graphiques

    if save:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        path = os.path.join(PLOTS_DIR, "training_history.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  → Courbes d'apprentissage sauvegardées : {path}")

    plt.show()


def evaluate_model(model, X_test, y_test_raw, y_test_enc):
    """
    Évalue le modèle sur les données de test et affiche les métriques détaillées.

    Effectue deux types d'évaluation :
    1. model.evaluate() → loss globale et accuracy globale
    2. classification_report → métriques détaillées par classe (precision, recall, f1)

    EXPLICATION DES MÉTRIQUES DU RAPPORT :
    ─────────────────────────────────────────────────────────────────────────
    Pour chaque classe (ex: "chat") :

    • Precision (précision) :
        Parmi toutes les images que le modèle a prédites comme "chat",
        quelle fraction était réellement des chats ?
        Formule : vrais positifs / (vrais positifs + faux positifs)
        → Mesure la fiabilité des prédictions positives.

    • Recall (rappel) :
        Parmi toutes les vraies images de chat dans le jeu de test,
        quelle fraction le modèle a-t-il correctement identifiée ?
        Formule : vrais positifs / (vrais positifs + faux négatifs)
        → Mesure la capacité à ne rien rater.

    • F1-score :
        Moyenne harmonique de precision et recall.
        Équilibre parfait : F1 = 1.0 signifie precision=1 ET recall=1.
        Formule : 2 × (precision × recall) / (precision + recall)
    ─────────────────────────────────────────────────────────────────────────

    Paramètres :
        model      : modèle Keras entraîné
        X_test     : images de test normalisées [0.0, 1.0] — forme (10000, 32, 32, 3)
        y_test_raw : étiquettes de test brutes (entiers 0-9) — forme (10000, 1)
        y_test_enc : étiquettes de test One-Hot — forme (10000, 10)

    Retourne :
        y_pred_classes : tableau des classes prédites (entiers 0-9)
        test_accuracy  : accuracy globale (flottant entre 0 et 1)
    """
    print("\n[INFO] Évaluation sur le jeu de test...")

    # model.evaluate() : calcule loss et accuracy sur l'ensemble des données de test.
    # verbose=0 : affichage silencieux (pas de barre de progression)
    test_loss, test_accuracy = model.evaluate(X_test, y_test_enc, verbose=0)
    print(f"\n  ┌────────────────────────────────────────")
    print(f"  │  Test Loss     : {test_loss:.4f}")
    # :.4f = format flottant avec 4 décimales
    print(f"  │  Test Accuracy : {test_accuracy:.4f}  ({test_accuracy * 100:.2f}%)")
    print(f"  └────────────────────────────────────────")

    # model.predict() : calcule les probabilités pour chaque classe sur X_test.
    # verbose=0 : silencieux
    # Retourne un tableau de forme (10000, 10) : 10 probabilités par image.
    y_pred_proba = model.predict(X_test, verbose=0)

    # np.argmax(..., axis=1) : trouve l'indice de la probabilité maximale pour
    # chaque image → la "classe prédite" en entier.
    # axis=1 : on prend l'argmax sur l'axe des classes (les 10 probabilités)
    y_pred_classes = np.argmax(y_pred_proba, axis=1)
    # Résultat : tableau 1D de 10 000 entiers (0-9), un par image de test

    # flatten() : convertit (10000, 1) en (10000,) — nécessaire pour classification_report
    y_true_classes = y_test_raw.flatten()

    # Rapport de classification par classe
    print("\n[INFO] Rapport de classification par classe :\n")
    print(classification_report(
        y_true_classes,  # Vraies classes (étiquettes réelles)
        y_pred_classes,  # Classes prédites par le modèle
        target_names=CLASS_NAMES,  # Noms lisibles des classes
        digits=3         # Nombre de décimales dans le rapport
    ))

    return y_pred_classes, test_accuracy


def plot_confusion_matrix(y_true, y_pred, save=True):
    """
    Génère et sauvegarde la matrice de confusion du modèle.

    QU'EST-CE QUE LA MATRICE DE CONFUSION ?
        Tableau N×N (ici 10×10) qui croise les vraies classes
        avec les classes prédites.
        - Ligne i    : vraie classe i
        - Colonne j  : classe prédite j
        - Cellule(i,j) : nombre d'images de classe i prédites comme classe j

        La diagonale principale (i=j) = prédictions CORRECTES.
        Hors de la diagonale = erreurs.

        Exemple : une cellule (chat, chien) élevée signifie que le modèle
        confond souvent les chats avec des chiens → compréhensible !

    DEUX VERSIONS AFFICHÉES :
    1. Valeurs absolues : nombre d'images pour chaque combinaison
    2. Normalisée (%) : proportion, pour comparer équitablement entre classes

    Paramètres :
        y_true : tableau 1D des vraies classes (10000 entiers 0-9)
        y_pred : tableau 1D des classes prédites (10000 entiers 0-9)
        save   : si True, sauvegarde la figure
    """
    print("[INFO] Génération de la matrice de confusion...")

    # confusion_matrix() calcule le tableau N×N des comptages
    cm = confusion_matrix(y_true, y_pred)
    # cm[i][j] = nombre d'images de la vraie classe i prédites comme classe j

    # Normalisation ligne par ligne : chaque valeur est divisée par le total de sa ligne
    # astype("float") : conversion en décimaux pour la division
    # cm.sum(axis=1) : somme de chaque ligne (total par vraie classe)
    # [:, np.newaxis] : transforme le vecteur (10,) en colonne (10,1) pour la division broadcast
    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    # Figure avec 2 matrices côte à côte
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    fig.suptitle("Matrice de Confusion — Modèle CNN CIFAR-10", fontsize=14, fontweight="bold")

    # Boucle sur les 2 matrices (absolue et normalisée)
    for ax, data, title, fmt in zip(
        axes,
        [cm, cm_normalized],                    # Les deux matrices de données
        ["Valeurs absolues", "Normalisée (%)"],  # Les titres correspondants
        ["d", ".2f"]                             # Format des annotations : "d"=entier, ".2f"=décimal
    ):
        # sns.heatmap() : crée un graphique en "carte thermique" coloré
        sns.heatmap(
            data,
            annot=True,                    # annot=True : affiche les valeurs dans les cellules
            fmt=fmt,                       # Format d'affichage des valeurs
            cmap="Blues",                  # Palette de couleurs (bleu = plus foncé = valeur plus élevée)
            xticklabels=CLASS_NAMES,       # Étiquettes de l'axe X (classes prédites)
            yticklabels=CLASS_NAMES,       # Étiquettes de l'axe Y (vraies classes)
            linewidths=0.5,                # Épaisseur des lignes séparant les cellules
            ax=ax,                         # Sous-graphique cible
        )
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Classe Prédite", fontsize=11)   # Axe X
        ax.set_ylabel("Vraie Classe", fontsize=11)     # Axe Y
        ax.tick_params(axis="x", rotation=45)  # Labels X à 45° pour la lisibilité
        ax.tick_params(axis="y", rotation=0)   # Labels Y horizontaux

    plt.tight_layout()

    if save:
        os.makedirs(CONFUSION_MATRIX_DIR, exist_ok=True)
        path = os.path.join(CONFUSION_MATRIX_DIR, "confusion_matrix.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  → Matrice de confusion sauvegardée : {path}")

    plt.show()


def show_prediction_samples(model, X_test, y_test_raw, num_samples=20, save=True):
    """
    Affiche une grille d'images de test avec les prédictions du modèle.

    Chaque image est annotée avec :
    - ✓ en VERT si la prédiction est correcte (classe prédite = vraie classe)
    - ✗ en ROUGE si c'est une erreur, avec la vraie classe entre parenthèses

    C'est une visualisation qualitative très utile pour comprendre
    les types d'erreurs du modèle.

    Paramètres :
        model       : modèle Keras entraîné
        X_test      : images de test normalisées
        y_test_raw  : vraies étiquettes (entiers 0-9) — forme (10000, 1)
        num_samples : nombre d'images à afficher (défaut : 20)
        save        : si True, sauvegarde la figure
    """
    print("[INFO] Génération des exemples de prédiction...")
    # Fixation de la graine pour que les mêmes images soient sélectionnées
    np.random.seed(42)

    # Sélection aléatoire de num_samples indices parmi les 10 000 images de test
    indices = np.random.choice(len(X_test), num_samples, replace=False)
    images      = X_test[indices]               # Sous-tableau des images sélectionnées
    true_labels = y_test_raw.flatten()[indices] # Vraies étiquettes (entiers 0-9)

    # Prédiction du modèle sur les images sélectionnées
    y_pred_proba = model.predict(images, verbose=0)   # Probabilités : forme (num_samples, 10)
    pred_labels  = np.argmax(y_pred_proba, axis=1)    # Classes prédites : entiers 0-9
    confidence   = np.max(y_pred_proba, axis=1)       # Confiances : probabilité max pour chaque image

    # Disposition en grille : num_samples images sur 5 colonnes, plusieurs lignes
    cols = 5                            # Nombre de colonnes dans la grille
    rows = num_samples // cols          # Nombre de lignes = 20 // 5 = 4
    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 3))
    fig.suptitle("Exemples de prédiction (vert=correct, rouge=erreur)", fontsize=13)

    # axes.flat : itère sur tous les sous-graphiques dans l'ordre (ligne par ligne)
    for idx, ax in enumerate(axes.flat):
        ax.imshow(images[idx])  # Affichage de l'image (déjà normalisée, matplotlib l'affiche bien)
        ax.axis("off")          # Masquage des axes

        # Comparaison prédiction vs vraie étiquette
        correct = (pred_labels[idx] == true_labels[idx])  # True si correct, False sinon
        color = "green" if correct else "red"              # Couleur du titre

        if correct:
            # Prédiction juste : affichage de la classe prédite et de la confiance
            title = (f"✓ {CLASS_NAMES[pred_labels[idx]]}\n"
                     f"({confidence[idx] * 100:.1f}%)")
        else:
            # Erreur : affichage de la prédiction erronée et de la vraie classe
            title = (f"✗ {CLASS_NAMES[pred_labels[idx]]}\n"
                     f"(vrai: {CLASS_NAMES[true_labels[idx]]})")

        ax.set_title(title, color=color, fontsize=8)

    plt.tight_layout()

    if save:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        path = os.path.join(PLOTS_DIR, "prediction_samples.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  → Exemples de prédiction sauvegardés : {path}")

    plt.show()
