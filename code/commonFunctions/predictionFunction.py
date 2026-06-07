"""
Fonctions de prediction pour les modeles lineaires et MLP.
"""

from commonFunctions.activationFunctions import *
from commonFunctions.evaluationFunctions import *
from commonFunctions.scoreComponents import *
import numpy as np


def predict_linear(X, A, b):
    """
    Entree : X : donnees ; A, b : parametres du modele lineaire.
    Sortie : Tableau des classes predites.
    Description : Calcule les predictions du modele lineaire pour chaque exemple.
    """
    preds = []

    for i in range(len(X)):
        x = reshape_image_to_column_vector(X[i])

        o = calculate_score(x, A, b)
        P = softmax(o)

        y_pred = predict_target_value(P)
        preds.append(y_pred)


    return np.array(preds)




def predict_mlp_general(X, W, b):
    """
    Entree : X : donnees ; W, b : parametres du MLP.
    Sortie : Tableau des classes predites.
    Description : Calcule les predictions d un MLP general pour chaque exemple.
    """

    nb_layers = len(W) - 1
    predictions = []

    for i in range(len(X)):

        x = reshape_image_to_column_vector(X[i])
        z = x

        for h in range(1, nb_layers):
            o = calculate_score(z, W[h], b[h])
            z = relu(o)

        o_final = calculate_score(z, W[nb_layers], b[nb_layers])
        P = softmax(o_final)

        y_pred = predict_target_value(P)
        predictions.append(y_pred)

    return np.array(predictions)