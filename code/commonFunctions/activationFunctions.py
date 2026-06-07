
"""
Fonctions d activation utilisees par les modeles du projet.
"""

import numpy as np

# Appliquer softmax à o_k qu'on nommera P, donc une matrice colonne de probabilités,
# La fonction softmax convertit le vecteur de scores en un vecteur de probabilités positives dont la somme vaut 1.
def softmax(o):
    """
    Entree : o : vecteur de scores.
    Sortie : Vecteur de probabilites.
    Description : Transforme les scores en probabilites dont la somme vaut 1.
    """
    e = np.exp(o - np.max(o))
    return e / e.sum()



def relu(o):
    """
    Entree : o : tableau de valeurs.
    Sortie : Tableau avec valeurs negatives remplacees par 0.
    Description : Applique la fonction d activation ReLU.
    """
    return np.maximum(0, o)

def relu_prime(o):
    """
    Entree : o : tableau de valeurs avant activation.
    Sortie : Gradient de ReLU sous forme de 0 et 1.
    Description : Calcule la derivee element par element de ReLU.
    """
    return (o > 0).astype(float)