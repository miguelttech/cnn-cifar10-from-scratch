"""
src/train.py — Compilation et entraînement du modèle CNN
==========================================================

RÔLE DE CE FICHIER :
    Ce module contient deux fonctions principales :
    1. compile_model()  : configure le modèle pour l'entraînement
                          (choix de l'optimiseur, de la fonction de coût, des métriques)
    2. train_model()    : lance l'entraînement proprement dit

QU'EST-CE QUE LA COMPILATION D'UN MODÈLE KERAS ?
    Avant d'entraîner un réseau de neurones, Keras a besoin de 3 informations :
    ┌─────────────────────────────────────────────────────────────────────┐
    │  1. OPTIMIZER  (optimiseur)   : comment mettre à jour les poids     │
    │  2. LOSS       (perte)        : comment mesurer l'erreur            │
    │  3. METRICS    (métriques)    : comment évaluer les performances    │
    └─────────────────────────────────────────────────────────────────────┘

QU'EST-CE QUE L'ENTRAÎNEMENT ?
    À chaque lot (batch) d'images :
        1. Le réseau voit les images → calcule ses prédictions
        2. La fonction de coût compare prédictions et vraies étiquettes
        3. La rétropropagation (backpropagation) calcule les gradients
        4. L'optimiseur ajuste les poids pour réduire l'erreur
    Ce cycle se répète pour chaque lot, puis pour chaque époque.

LES CALLBACKS :
    Des fonctions automatiques appelées par Keras à la fin de chaque époque
    pour surveiller l'entraînement et agir en conséquence.
"""

import os          # Module système : gestion des dossiers
import datetime    # Module standard pour obtenir la date et l'heure actuelles

from tensorflow.keras.callbacks import (
    EarlyStopping,       # Arrête l'entraînement si les performances stagnent
    ModelCheckpoint,     # Sauvegarde le modèle quand les performances s'améliorent
    ReduceLROnPlateau,   # Réduit le taux d'apprentissage quand les performances stagnent
)
from tensorflow.keras.optimizers import Adam  # Optimiseur Adam (algorithme d'optimisation)

from config import (
    LEARNING_RATE,            # Taux d'apprentissage initial : 0.001
    EPOCHS,                   # Nombre maximum d'époques : 100
    EARLY_STOPPING_PATIENCE,  # Patience avant arrêt : 15 époques sans amélioration
    BEST_MODEL_PATH,          # Chemin de sauvegarde du meilleur modèle
    MODELS_DIR                # Dossier des modèles sauvegardés
)


def compile_model(model):
    """
    Configure le modèle Keras pour l'entraînement.

    "Compiler" un modèle en Keras signifie lui associer :
    - Un algorithme d'optimisation (pour mettre à jour les poids)
    - Une fonction de coût / perte (pour mesurer l'erreur)
    - Des métriques (pour suivre les performances)

    DÉTAIL DE CHAQUE COMPOSANT :

    ► OPTIMISEUR : Adam (Adaptive Moment Estimation)
        Algorithme d'optimisation par descente de gradient adaptatif.
        Il ajuste automatiquement le taux d'apprentissage pour chaque paramètre
        en fonction de l'historique des gradients.
        Avantages par rapport à la descente de gradient classique (SGD) :
            - Converge plus rapidement
            - Robuste aux gradients bruités (données variées)
            - Nécessite peu de réglages manuels
        learning_rate=0.001 est la valeur par défaut recommandée.

    ► LOSS : categorical_crossentropy (entropie croisée catégorielle)
        Mesure l'écart entre la distribution prédite et la vraie distribution.
        Formule mathématique : −Σ y_vrai × log(y_prédit)
        → Utilisée quand les étiquettes sont en format One-Hot.
        → Plus la prédiction est confiante ET correcte → loss proche de 0.
        → Si le modèle est très sûr mais faux → loss très élevée (pénalité forte).

    ► METRIC : accuracy (précision / exactitude)
        Proportion de prédictions correctes sur l'ensemble des exemples.
        Plus parlante que la loss pour comprendre les performances globales.
        Exemple : accuracy=0.84 → 84% des images sont correctement classées.

    Paramètre :
        model : modèle Keras non compilé (créé par build_cnn_model())

    Retourne :
        model : le même modèle, maintenant compilé et prêt à l'entraînement
    """
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),  # Algorithme d'optimisation
        loss="categorical_crossentropy",              # Fonction de coût (perte)
        metrics=["accuracy"],                         # Métriques à afficher
    )
    print(f"[INFO] Modèle compilé — Optimizer=Adam(lr={LEARNING_RATE}), Loss=crossentropy")
    return model


def get_callbacks():
    """
    Crée et retourne la liste des callbacks (fonctions automatiques) utilisés
    pendant l'entraînement.

    Un callback est une fonction que Keras appelle automatiquement à la fin
    de chaque époque ou lot. Ils permettent d'automatiser des actions de
    surveillance et de contrôle sans intervenir manuellement.

    Callbacks utilisés :

    ► EarlyStopping (arrêt anticipé) :
        Surveille val_loss (perte sur les données de validation).
        Si val_loss ne descend plus pendant EARLY_STOPPING_PATIENCE époques
        consécutives → arrêt automatique de l'entraînement.
        restore_best_weights=True : à l'arrêt, les poids reviennent
        automatiquement à ceux de la MEILLEURE époque.
        → Évite le surapprentissage (overfitting) et économise du temps.

    ► ModelCheckpoint (sauvegarde du meilleur modèle) :
        Surveille val_accuracy (précision sur les données de validation).
        À chaque fois que val_accuracy atteint un nouveau maximum historique,
        sauvegarde le modèle dans le fichier BEST_MODEL_PATH.
        save_best_only=True : n'écrase le fichier que si c'est réellement meilleur.
        → Garantit que le fichier .keras contient toujours le meilleur modèle.

    ► ReduceLROnPlateau (réduction du taux d'apprentissage sur plateau) :
        Un "plateau" = val_loss qui stagne sans diminuer.
        Quand un plateau est détecté (pendant 7 époques), le learning rate
        est multiplié par factor=0.5 (divisé par 2).
        Principe : si les grands pas ne font plus avancer, faire de petits pas.
        min_lr=1e-6 : le taux d'apprentissage ne descend jamais en dessous de 0.000001.

    Retourne :
        callbacks : liste des 3 objets callback prêts à être passés à model.fit()
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    # exist_ok=True : ne génère pas d'erreur si le dossier existe déjà

    # Dossier de logs TensorBoard (outil de visualisation en temps réel)
    # Le nom inclut la date/heure pour distinguer différents entraînements
    log_dir = os.path.join("logs", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    # strftime = "string format time" : formate la date/heure en chaîne de caractères
    # "%Y%m%d-%H%M%S" → exemple : "20240420-163000"

    callbacks = [
        # ── Callback 1 : Arrêt anticipé ────────────────────────────────────
        EarlyStopping(
            monitor="val_loss",                    # Métrique surveillée : perte sur validation
            patience=EARLY_STOPPING_PATIENCE,      # Nb d'époques sans amélioration tolérées
            restore_best_weights=True,             # Recharge les meilleurs poids à l'arrêt
            verbose=1,                             # verbose=1 : affiche un message si déclenché
        ),

        # ── Callback 2 : Sauvegarde du meilleur modèle ─────────────────────
        ModelCheckpoint(
            filepath=BEST_MODEL_PATH,   # Chemin du fichier de sauvegarde
            monitor="val_accuracy",     # Déclenche la sauvegarde quand val_accuracy s'améliore
            save_best_only=True,        # N'écrase que si c'est meilleur que la précédente sauvegarde
            verbose=1,
        ),

        # ── Callback 3 : Réduction du taux d'apprentissage ─────────────────
        ReduceLROnPlateau(
            monitor="val_loss",  # Métrique surveillée : perte sur validation
            factor=0.5,          # Multiplicateur : nouveau_LR = LR × 0.5 (division par 2)
            patience=7,          # Nb d'époques de plateau avant réduction du LR
            min_lr=1e-6,         # Valeur minimale du learning rate (1e-6 = 0.000001)
            verbose=1,
        ),
    ]

    print(f"[INFO] Callbacks configurés : EarlyStopping (patience={EARLY_STOPPING_PATIENCE}), "
          f"ModelCheckpoint, ReduceLROnPlateau")
    return callbacks


def train_model(model, train_generator, val_generator,
                steps_per_epoch, validation_steps, epochs=EPOCHS):
    """
    Lance l'entraînement du modèle CNN sur les données fournies.

    Cette fonction appelle model.fit(), la fonction centrale de Keras
    qui orchestre l'entraînement époque par époque.

    À chaque époque, Keras :
        1. Parcourt tous les lots du train_generator
        2. Pour chaque lot : forward pass → calcul de la loss → backpropagation
        3. Calcule la loss et l'accuracy sur val_generator (sans modifier les poids)
        4. Appelle chaque callback (EarlyStopping, ModelCheckpoint, ReduceLR...)
        5. Affiche le résumé de l'époque (si verbose=1)

    Paramètres :
        model            : modèle CNN compilé (prêt à l'entraînement)
        train_generator  : flux tf.data.Dataset d'entraînement (avec augmentation)
        val_generator    : flux tf.data.Dataset de validation (normalisation seule)
        steps_per_epoch  : nombre de lots à traiter par époque d'entraînement
        validation_steps : nombre de lots à traiter par époque de validation
        epochs           : nombre maximum d'époques (défaut : valeur de config.py)

    Retourne :
        history : objet History de Keras contenant l'évolution des métriques
                  époque par époque → utilisé pour tracer les courbes d'apprentissage.
                  history.history["loss"]         → liste des loss d'entraînement
                  history.history["val_loss"]     → liste des loss de validation
                  history.history["accuracy"]     → liste des accuracy d'entraînement
                  history.history["val_accuracy"] → liste des accuracy de validation
    """
    print("\n[INFO] Début de l'entraînement...")
    print(f"  → Époques max      : {epochs}")
    print(f"  → Steps/époque     : {steps_per_epoch}")
    print(f"  → Validation steps : {validation_steps}")
    print("-" * 55)

    history = model.fit(
        train_generator,                     # Flux de données d'entraînement
        steps_per_epoch=steps_per_epoch,     # Nb de lots par époque
        epochs=epochs,                       # Nb maximum d'époques
        validation_data=val_generator,       # Flux de données de validation
        validation_steps=validation_steps,   # Nb de lots de validation par époque
        callbacks=get_callbacks(),           # Appelle get_callbacks() pour obtenir la liste
        verbose=1,                           # verbose=1 : affiche la barre de progression
    )

    print("\n[INFO] Entraînement terminé.")
    return history  # Retourne l'historique pour tracer les courbes plus tard
