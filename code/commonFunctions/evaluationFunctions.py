
"""
Fonctions communes pour evaluation, pertes, gradients et manipulation des exemples.
"""

import numpy as np

# Identifier le maximum de softmax(o_k) et retourner l'indice de ce maximum,
# qui correspond à la classe prédite par le modèle
def predict_target_value(P):
    """
    Entree : P : probabilites par classe.
    Sortie : Indice de la classe predite.
    Description : Selectionne la classe ayant la probabilite maximale.
    """
    return np.argmax(P)

# Fonction pour initaliser l'encodage one-hot des labels
def initialize_one_hot_encoding(num_classes):
    """
    Entree : num_classes : nombre total de classes.
    Sortie : Matrice identite servant d encodage one-hot.
    Description : Prepare l encodage one-hot des labels.
    """
    return np.eye(num_classes)

#fonctions pour calculer la perte d'entropie croisée et les gradients nécessaires pour la rétropropagation dans le modèle linéaire.
def cross_entropy(P, y_one_hot):
    """
    Entree : P : probabilites predites ; y_one_hot : label encode.
    Sortie : Valeur de la perte cross-entropy.
    Description : Mesure l ecart entre la prediction et la vraie classe.
    """
    return -np.sum(y_one_hot * np.log(P + 1e-9))


def gradient_o(P, y_one_hot):
    """
    Entree : P : probabilites predites ; y_one_hot : label encode.
    Sortie : Gradient de la loss par rapport aux scores.
    Description : Calcule le gradient de sortie pour softmax avec cross-entropy.
    """
    return P - y_one_hot


def gradient_W(x, grad_o):
    """
    Entree : x : entree de la couche ; grad_o : gradient de sortie.
    Sortie : Gradient des poids.
    Description : Calcule le gradient associe a la matrice de poids.
    """
    return grad_o @ x.T

def gradient_b(grad_o):
    """
    Entree : grad_o : gradient de sortie.
    Sortie : Gradient du biais.
    Description : Renvoie le gradient associe au biais.
    """
    return grad_o


def one_image_data_train(x_train, i):
    """
    Entree : x_train : donnees ; i : indice.
    Sortie : Image ou vecteur a l indice i.
    Description : Recupere un exemple d entrainement.
    """
    return x_train[i]

def reshape_image_to_column_vector(image_vector) : 
    """
    Entree : image_vector : vecteur image.
    Sortie : Vecteur colonne.
    Description : Met une image aplatie au format colonne pour les calculs matriciels.
    """
    return image_vector.reshape(len(image_vector), 1)

def one_image_target_value(y_train, i):
    """
    Entree : y_train : labels ; i : indice.
    Sortie : Label a l indice i.
    Description : Recupere la classe associee a un exemple.
    """
    return y_train[i]


def update_parameters(W, b, learning_rate, grad_W, grad_b):
    """
    Entree : W, b : parametres ; learning_rate : pas ; grad_W, grad_b : gradients.
    Sortie : Parametres W et b mis a jour.
    Description : Effectue une etape de descente de gradient.
    """
    W = W - learning_rate * grad_W
    b = b - learning_rate * grad_b

    return W, b



def add_loss_to_total_loss(total_loss, loss):
    """
    Entree : total_loss : cumul actuel ; loss : perte courante.
    Sortie : Nouveau cumul de perte.
    Description : Ajoute la perte d un exemple au total de l epoch.
    """
    return total_loss + loss

def calculate_average_loss(total_loss, num_examples):
    """
    Entree : total_loss : somme des pertes ; num_examples : nombre d exemples.
    Sortie : Perte moyenne.
    Description : Calcule la loss moyenne sur un ensemble.
    """
    return total_loss / num_examples

def append_loss(losses, loss_moyenne):
    """
    Entree : losses : liste des pertes ; loss_moyenne : nouvelle valeur.
    Sortie : Aucune sortie retournee.
    Description : Ajoute la perte moyenne a l historique.
    """
    losses.append(loss_moyenne)


def supervised_learning(epoch, epochs, loss_moyenne):
    """
    Entree : epoch : epoch courante ; epochs : total ; loss_moyenne : perte moyenne.
    Sortie : Aucune sortie retournee.
    Description : Affiche l avancement de l apprentissage supervise.
    """
    print(f"Epoch {epoch+1}/{epochs} - Loss: {loss_moyenne:.4f}")
