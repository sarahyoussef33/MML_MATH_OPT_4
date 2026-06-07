"""
Entraînement des réseaux de neurones multicouches faits avec NumPy.
"""

import numpy as np

from commonFunctions.activationFunctions import relu, relu_prime, softmax
from commonFunctions.evaluationFunctions import (
    cross_entropy,
    predict_target_value,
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
    Sinon, on prend max(label) + 1, ce qui est plus sûr que len(np.unique(y_train)).
    """

    if num_classes is not None:
        return int(num_classes)

    return int(np.max(y_train)) + 1


def check_training_data(X_train, y_train, num_classes):
    """
    Vérifie que les données d'entraînement sont utilisables.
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


def layer_model_one_hidden_layer(
    X_train,
    y_train,
    epochs,
    learning_rate,
    hidden_layer_size,
    num_classes=None
):
    """
    Entraîne un MLP avec une seule couche cachée.
    """

    input_size = X_train.shape[1]
    num_classes = get_number_of_classes(y_train, num_classes)
    check_training_data(X_train, y_train, num_classes)

    W1 = weights_initialization(input_size, hidden_layer_size, scale=0.1)
    b1 = bias_initialization(hidden_layer_size)

    W2 = weights_initialization(hidden_layer_size, num_classes, scale=0.01)
    b2 = bias_initialization(num_classes)

    I_classes = initialize_one_hot_encoding(num_classes)

    losses = []
    accuracies = []

    for epoch in range(epochs):

        total_loss = 0.0
        nb_correct = 0

        for i in range(len(X_train)):

            x = reshape_image_to_column_vector(one_image_data_train(X_train, i))
            y = int(one_image_target_value(y_train, i))

            if y >= num_classes:
                raise ValueError(f"Label {y} invalide pour num_classes={num_classes}.")

            y_one_hot = I_classes[y].reshape(num_classes, 1)

            o1 = calculate_score(x, W1, b1)
            z1 = relu(o1)

            o2 = calculate_score(z1, W2, b2)
            P = softmax(o2)

            y_pred = predict_target_value(P)

            loss = cross_entropy(P, y_one_hot)
            total_loss = add_loss_to_total_loss(total_loss, loss)

            if y_pred == y:
                nb_correct += 1

            delta_sortie = gradient_o(P, y_one_hot)

            gW2 = gradient_W(z1, delta_sortie)
            gb2 = gradient_b(delta_sortie)

            delta1 = (W2.T @ delta_sortie) * relu_prime(o1)

            gW1 = gradient_W(x, delta1)
            gb1 = gradient_b(delta1)

            W1, b1 = update_parameters(W1, b1, learning_rate, gW1, gb1)
            W2, b2 = update_parameters(W2, b2, learning_rate, gW2, gb2)

        loss_moyenne = calculate_average_loss(total_loss, len(X_train))
        accuracy = nb_correct / len(X_train)

        append_loss(losses, loss_moyenne)
        accuracies.append(accuracy)

        print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"Loss: {loss_moyenne:.4f} - "
            f"Accuracy: {accuracy:.4f}"
        )

    return W1, b1, W2, b2, losses, accuracies


def layer_model_two_hidden_layers(
    X_train,
    y_train,
    epochs=10,
    learning_rate=0.01,
    first_hidden_layer_size=128,
    second_hidden_layer_size=64,
    num_classes=None
):
    """
    Entraîne un MLP avec deux couches cachées.
    """

    p1 = first_hidden_layer_size
    p2 = second_hidden_layer_size

    input_size = X_train.shape[1]
    num_classes = get_number_of_classes(y_train, num_classes)
    check_training_data(X_train, y_train, num_classes)

    W1 = weights_initialization(input_size, p1, scale=0.01)
    b1 = bias_initialization(p1)

    W2 = weights_initialization(p1, p2, scale=0.01)
    b2 = bias_initialization(p2)

    W3 = weights_initialization(p2, num_classes, scale=0.01)
    b3 = bias_initialization(num_classes)

    I_classes = initialize_one_hot_encoding(num_classes)

    losses = []
    accuracies = []

    for epoch in range(epochs):

        total_loss = 0.0
        nb_correct = 0

        for i in range(len(X_train)):

            x = reshape_image_to_column_vector(one_image_data_train(X_train, i))
            y = int(one_image_target_value(y_train, i))

            if y >= num_classes:
                raise ValueError(f"Label {y} invalide pour num_classes={num_classes}.")

            y_one_hot = I_classes[y].reshape(num_classes, 1)

            o1 = calculate_score(x, W1, b1)
            z1 = relu(o1)

            o2 = calculate_score(z1, W2, b2)
            z2 = relu(o2)

            o3 = calculate_score(z2, W3, b3)
            P = softmax(o3)

            y_pred = predict_target_value(P)

            loss = cross_entropy(P, y_one_hot)
            total_loss = add_loss_to_total_loss(total_loss, loss)

            if y_pred == y:
                nb_correct += 1

            delta3 = gradient_o(P, y_one_hot)

            gW3 = gradient_W(z2, delta3)
            gb3 = gradient_b(delta3)

            delta2 = (W3.T @ delta3) * relu_prime(o2)

            gW2 = gradient_W(z1, delta2)
            gb2 = gradient_b(delta2)

            delta1 = (W2.T @ delta2) * relu_prime(o1)

            gW1 = gradient_W(x, delta1)
            gb1 = gradient_b(delta1)

            W1, b1 = update_parameters(W1, b1, learning_rate, gW1, gb1)
            W2, b2 = update_parameters(W2, b2, learning_rate, gW2, gb2)
            W3, b3 = update_parameters(W3, b3, learning_rate, gW3, gb3)

        loss_moyenne = calculate_average_loss(total_loss, len(X_train))
        accuracy = nb_correct / len(X_train)

        append_loss(losses, loss_moyenne)
        accuracies.append(accuracy)

        print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"Loss: {loss_moyenne:.4f} - "
            f"Accuracy: {accuracy:.4f}"
        )

    return W1, b1, W2, b2, W3, b3, losses, accuracies


def train_mlp_general(
    X_train,
    y_train,
    hidden_layers_sizes,
    epochs=10,
    learning_rate=0.01,
    num_classes=None
):
    """
    Entraîne un MLP avec un nombre variable de couches cachées.
    """

    input_size = X_train.shape[1]
    num_classes = get_number_of_classes(y_train, num_classes)
    check_training_data(X_train, y_train, num_classes)

    sizes = [input_size] + hidden_layers_sizes + [num_classes]
    nb_layers = len(sizes) - 1

    W = [None]
    b = [None]

    for h in range(1, nb_layers + 1):
        W_h = weights_initialization(sizes[h - 1], sizes[h], scale=0.01)
        b_h = bias_initialization(sizes[h])

        W.append(W_h)
        b.append(b_h)

    I_classes = initialize_one_hot_encoding(num_classes)

    losses = []
    accuracies = []

    for epoch in range(epochs):

        total_loss = 0.0
        nb_correct = 0

        for i in range(len(X_train)):

            x = reshape_image_to_column_vector(one_image_data_train(X_train, i))
            y = int(one_image_target_value(y_train, i))

            if y >= num_classes:
                raise ValueError(f"Label {y} invalide pour num_classes={num_classes}.")

            y_one_hot = I_classes[y].reshape(num_classes, 1)

            z = [None] * (nb_layers + 1)
            o = [None] * (nb_layers + 1)

            z[0] = x

            for h in range(1, nb_layers):
                o[h] = calculate_score(z[h - 1], W[h], b[h])
                z[h] = relu(o[h])

            o[nb_layers] = calculate_score(
                z[nb_layers - 1],
                W[nb_layers],
                b[nb_layers]
            )

            P = softmax(o[nb_layers])
            y_pred = predict_target_value(P)

            loss = cross_entropy(P, y_one_hot)
            total_loss = add_loss_to_total_loss(total_loss, loss)

            if y_pred == y:
                nb_correct += 1

            delta = [None] * (nb_layers + 1)
            gW = [None] * (nb_layers + 1)
            gb = [None] * (nb_layers + 1)

            delta[nb_layers] = gradient_o(P, y_one_hot)

            gW[nb_layers] = gradient_W(
                z[nb_layers - 1],
                delta[nb_layers]
            )
            gb[nb_layers] = gradient_b(delta[nb_layers])

            for h in range(nb_layers - 1, 0, -1):
                delta[h] = (W[h + 1].T @ delta[h + 1]) * relu_prime(o[h])

                gW[h] = gradient_W(z[h - 1], delta[h])
                gb[h] = gradient_b(delta[h])

            for h in range(1, nb_layers + 1):
                W[h], b[h] = update_parameters(
                    W[h],
                    b[h],
                    learning_rate,
                    gW[h],
                    gb[h]
                )

        loss_moyenne = calculate_average_loss(total_loss, len(X_train))
        accuracy = nb_correct / len(X_train)

        append_loss(losses, loss_moyenne)
        accuracies.append(accuracy)

        print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"Loss: {loss_moyenne:.4f} - "
            f"Accuracy: {accuracy:.4f}"
        )

    return W, b, losses, accuracies