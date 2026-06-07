"""
Entraînement du modèle linéaire commun aux différents datasets.
"""

import numpy as np

from commonFunctions.activationFunctions import softmax
from commonFunctions.evaluationFunctions import (
    cross_entropy,
    supervised_learning,
    initialize_one_hot_encoding,
    reshape_image_to_column_vector,
    one_image_data_train,
    one_image_target_value,
    gradient_o,
    gradient_W,
    gradient_b,
    update_parameters,
    add_loss_to_total_loss,
    calculate_average_loss,
    append_loss
)
from commonFunctions.scoreComponents import (
    weights_initialization,
    bias_initialization,
    calculate_score
)


def get_number_of_classes(y_train, num_classes=None):
    """
    Retourne le nombre de classes.

    Si num_classes est donné, on l'utilise.
    Sinon, on prend max(label) + 1.
    """

    if num_classes is not None:
        return int(num_classes)

    return int(np.max(y_train)) + 1


def check_training_data(X_train, y_train, num_classes):
    """
    Vérifie que les données d'entraînement sont cohérentes.
    """

    if len(X_train) == 0:
        raise ValueError("Le dataset d'entraînement est vide.")

    if len(y_train) == 0:
        raise ValueError("Le tableau des labels est vide.")

    if len(X_train) != len(y_train):
        raise ValueError(
            f"X_train et y_train n'ont pas la même taille : "
            f"{len(X_train)} images contre {len(y_train)} labels."
        )

    if np.min(y_train) < 0:
        raise ValueError("Les labels doivent être positifs ou nuls.")

    if np.max(y_train) >= num_classes:
        raise ValueError(
            f"Label maximal {np.max(y_train)} invalide pour num_classes={num_classes}."
        )


def train_linear(
    X_train,
    y_train,
    epochs=10,
    learning_rate=0.01,
    num_classes=None
):
    """
    Entraîne un classifieur linéaire avec softmax + cross-entropy.

    Sortie :
        A : matrice des poids.
        b : biais.
        losses : historique des pertes.
    """

    input_size = X_train.shape[1]
    num_classes = get_number_of_classes(y_train, num_classes)
    check_training_data(X_train, y_train, num_classes)

    A = weights_initialization(input_size, num_classes)
    b = bias_initialization(num_classes)

    I_classes = initialize_one_hot_encoding(num_classes)

    losses = []

    for epoch in range(epochs):

        total_loss = 0.0

        for i in range(len(X_train)):

            x = reshape_image_to_column_vector(one_image_data_train(X_train, i))
            y = int(one_image_target_value(y_train, i))

            if y >= num_classes:
                raise ValueError(
                    f"Label {y} invalide pour num_classes={num_classes}."
                )

            y_one_hot = I_classes[y].reshape(num_classes, 1)

            o = calculate_score(x, A, b)
            P = softmax(o)

            loss = cross_entropy(P, y_one_hot)

            grad_o = gradient_o(P, y_one_hot)
            grad_A = gradient_W(x, grad_o)
            grad_b = gradient_b(grad_o)

            A, b = update_parameters(A, b, learning_rate, grad_A, grad_b)

            total_loss = add_loss_to_total_loss(total_loss, loss)

        loss_moyenne = calculate_average_loss(total_loss, len(X_train))
        append_loss(losses, loss_moyenne)

        supervised_learning(epoch, epochs, loss_moyenne)

    return A, b, losses