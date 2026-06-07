"""
Fonctions de base pour initialiser les parametres et calculer les scores lineaires.
"""


import numpy as np

"""Dans ce fichier, nous trouverons les fonctions de base pour les modèles linéaires, utilisées dans plusieurs fichiers/parties.
"""

#fonctions pour initialiser les poids et les biais du modèle linéaire, en utilisant une distribution normale pour les poids et des zéros pour les biais.
def weights_initialization(input_size, output_size, scale = 0.01):
    """
    Entree : input_size : taille entree ; output_size : taille sortie ; scale : facteur.
    Sortie : Matrice de poids initialisee.
    Description : Initialise aleatoirement les poids d une couche.
    """
    return np.random.randn(output_size, input_size) * scale


def bias_initialization(output_size):
    """
    Entree : output_size : taille de sortie.
    Sortie : Vecteur colonne de biais.
    Description : Initialise les biais a zero.
    """
    return np.zeros((output_size, 1))


def calculate_score(x, W, b):
    """
    Entree : x : entree ; W : poids ; b : biais.
    Sortie : Score lineaire de la couche.
    Description : Calcule W @ x + b.
    """
    return W @ x + b

