# src/__init__.py — Fichier de déclaration du package Python
# ============================================================
#
# RÔLE DE CE FICHIER :
#   Sa seule présence dans un dossier indique à Python que ce dossier
#   est un "package" (module) et non un simple dossier.
#
#   Sans ce fichier, l'instruction "from src.model import build_cnn_model"
#   dans main.py échouerait avec une erreur "No module named 'src'".
#
#   Ce fichier peut rester vide — son existence suffit.
#   Il peut aussi contenir des imports pour simplifier l'accès aux fonctions
#   du package, mais ce n'est pas obligatoire ici.
