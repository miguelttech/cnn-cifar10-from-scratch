# Classification d'Images CNN (CIFAR-10) 🧠📸

Bienvenue dans le projet de classification d'images ! le but construire un Réseau de Neurones Convolutif (CNN) de A à Z (from scratch) pour classer des images parmi 10 catégories différentes.

Ce projet a été réalisé dans le cadre de ma formation en Ingénierie Informatique à l'ENSPY (Yaoundé). L'objectif est double : créer un modèle performant et démontrer de solides compétences en Machine Learning et ingénierie logicielle.

---

## 🚀 Performances
- **Précision globale (Accuracy)** : **~84%**
- **Architecture** : CNN personnalisé construit de toutes pièces.
- **Régularisation** : Data Augmentation dynamique, BatchNormalization, Dropout et pénalité L2.

## 🛠️ Stack Technique
- **Langage** : Python 3.11+
- **Bibliothèques** : TensorFlow 2.x, Keras, NumPy, OpenCV, Matplotlib, Scikit-learn
- **Optimisation RAM** : Remplacement des convertisseurs gourmands par `tf.data.Dataset` (Performance Asynchrone sur CPU).

## 📁 Structure Professionnelle du Projet

```text
ML_CNN/
├── main.py             ← Lance le pipeline complet (train/eval/predict)
├── config.py           ← Tous les hyperparamètres modifiables sont ici
├── requirements.txt    ← Liste des librairies nécessaires
├── README.md           ← Vous êtes ici !
│
├── src/                
│   ├── data_loader.py   (Import & Visualisation de CIFAR-10)
│   ├── preprocessing.py (Normalisation, One-Hot Encoding)
│   ├── augmentation.py  (Data Augmentation à la volée via tf.data)
│   ├── model.py         (Le "Cerveau" : Architecture CNN + Dropout, etc.)
│   ├── train.py         (Compilation, Optimiseur Adam, Callbacks The early-stopping)
│   ├── evaluate.py      (Génération des métriques, Confusion Matrix)
│   └── predict.py       (Inférence sur de vraies photos)
│
├── models/              ← Le meilleur modèle '.keras' est conservé ici
├── results/             ← Tous vos graphiques de résultats finissent ici
└── data/sample_images/  ← Testez le modèle sur ces images !
```

## 🎮 Comment utiliser ce projet ?

1️⃣ **Installer les dépendances**
```bash
pip install -r requirements.txt
```

2️⃣ **Entraîner le CNN (Le Pipeline Entier)**
```bash
python main.py --mode train
```

3️⃣ **Tester sur une photo au choix !**
Prenez n'importe quelle photo sur internet (sans accents dans le nom du fichier) et essayez :
```bash
python main.py --mode predict --image data/sample_images/ma_voiture.jpg
```
