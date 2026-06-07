"""
Fonctions de visualisation avancées pour le projet ML.

Ce fichier permet de générer :
- les features apprises par la première couche d'un MLP ;
- les activations des couches cachées d'un MLP ;
- les courbes d'apprentissage loss / accuracy ;
- les heatmaps de comparaison ;
- les heatmaps de tuning ;
- les graphiques polaires de comparaison des modèles.
"""

import os
import math
import numpy as np
import matplotlib.pyplot as plt

try:
    import seaborn as sns
except ImportError:
    sns = None


# ==========================================================
# 0. Fonctions de sécurisation des formats W et b
# ==========================================================

def ensure_weight_list(W):
    """
    Convertit W en liste de matrices utilisables.

    Dans ce projet, W peut contenir un élément vide en position 0 :
        W[0] shape : ()
        W[1] shape : (256, 784)
        W[2] shape : (128, 256)
        ...

    Cette fonction supprime les éléments vides et garde seulement les vraies matrices.
    """

    if isinstance(W, dict):
        items = [W[k] for k in sorted(W.keys())]
    elif isinstance(W, (list, tuple)):
        items = list(W)
    else:
        items = [W]

    clean_weights = []

    for item in items:
        arr = np.array(item)

        # On ignore les scalaires / cases vides comme W[0] shape : ()
        if arr.ndim < 2:
            continue

        clean_weights.append(arr.astype(float))

    if len(clean_weights) == 0:
        raise ValueError("Aucune matrice de poids valide trouvée dans W.")

    return clean_weights


def ensure_bias_list(b):
    """
    Convertit b en liste de vecteurs utilisables.

    Dans ce projet, b peut contenir un élément vide en position 0 :
        b[0] shape : ()
        b[1] shape : (256, 1)
        ...

    Cette fonction supprime les éléments vides.
    """

    if isinstance(b, dict):
        items = [b[k] for k in sorted(b.keys())]
    elif isinstance(b, (list, tuple)):
        items = list(b)
    else:
        items = [b]

    clean_biases = []

    for item in items:
        arr = np.array(item)

        # On ignore les scalaires / cases vides comme b[0] shape : ()
        if arr.ndim < 1:
            continue

        arr = arr.astype(float).reshape(-1)
        clean_biases.append(arr)

    if len(clean_biases) == 0:
        raise ValueError("Aucun biais valide trouvé dans b.")

    return clean_biases


def print_mlp_debug_shapes(W, b):
    """
    Affiche les shapes des poids et biais du MLP après nettoyage.
    """

    W_list = ensure_weight_list(W)
    b_list = ensure_bias_list(b)

    print("\n=== DEBUG MLP SHAPES APRÈS NETTOYAGE ===")

    for i, matrix in enumerate(W_list):
        print(f"W[{i}] shape :", np.array(matrix).shape)

    for i, bias in enumerate(b_list):
        print(f"b[{i}] shape :", np.array(bias).shape)

    print("========================================\n")


# ==========================================================
# 1. Fonctions d'activation utiles pour refaire une propagation
# ==========================================================

def relu(z):
    return np.maximum(0, z)


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def apply_activation(z, activation_name):
    """
    Applique une activation selon son nom.
    """

    activation_name = activation_name.lower()

    if activation_name == "relu":
        return relu(z)

    if activation_name == "sigmoid":
        return sigmoid(z)

    if activation_name == "tanh":
        return np.tanh(z)

    if activation_name == "linear":
        return z

    raise ValueError(f"Activation non reconnue : {activation_name}")


# ==========================================================
# 2. Propagation MLP avec récupération des activations
# ==========================================================

def forward_mlp_with_activations(X, W, b, hidden_activation="relu"):
    """
    Recalcule la propagation avant d'un MLP.

    Le projet stocke souvent les poids sous la forme :
        W[l] = (neurones_sortie, neurones_entree)

    On gère donc deux cas :
        A @ W
        A @ W.T
    """

    W = ensure_weight_list(W)
    b = ensure_bias_list(b)

    if len(W) != len(b):
        raise ValueError(
            f"Nombre de matrices W différent du nombre de biais : "
            f"{len(W)} poids contre {len(b)} biais."
        )

    A = X
    pre_activations = []
    activations = []

    for layer_index in range(len(W)):
        W_layer = np.array(W[layer_index], dtype=float)
        b_layer = np.array(b[layer_index], dtype=float).reshape(1, -1)

        # Cas 1 : W est au format (entrée, sortie)
        if A.shape[1] == W_layer.shape[0]:
            Z = A @ W_layer + b_layer

        # Cas 2 : W est au format (sortie, entrée), comme dans ton projet
        elif A.shape[1] == W_layer.shape[1]:
            Z = A @ W_layer.T + b_layer

        else:
            raise ValueError(
                f"Dimensions incompatibles à la couche {layer_index + 1} : "
                f"A shape = {A.shape}, W shape = {W_layer.shape}, b shape = {b_layer.shape}"
            )

        pre_activations.append(Z)

        is_last_layer = layer_index == len(W) - 1

        if is_last_layer:
            A = softmax(Z)
        else:
            A = apply_activation(Z, hidden_activation)

        activations.append(A)

    return {
        "pre_activations": pre_activations,
        "activations": activations,
        "probabilities": activations[-1]
    }


# ==========================================================
# 3. Visualisation des features apprises par la première couche
# ==========================================================

def get_first_layer_as_pixels_by_neurons(W, image_shape):
    """
    Retourne la première matrice de poids au format :
        (nombre_pixels, nombre_neurones)

    Cela permet de reshaper chaque colonne en image 28x28.
    """

    W = ensure_weight_list(W)
    first_W = np.array(W[0], dtype=float)

    if first_W.ndim != 2:
        raise ValueError(f"W[0] doit être une matrice 2D. Shape reçue : {first_W.shape}")

    input_dim = int(np.prod(image_shape))

    # Format déjà attendu : (pixels, neurones)
    if first_W.shape[0] == input_dim:
        return first_W

    # Format du projet : (neurones, pixels)
    if first_W.shape[1] == input_dim:
        return first_W.T

    raise ValueError(
        f"Impossible de trouver la dimension d'entrée dans W[0]. "
        f"Shape reçue : {first_W.shape}, input_dim attendu : {input_dim}"
    )


def visualize_mlp_first_layer_features(
    W,
    image_shape,
    output_path,
    n_neurons=25,
    title="Features apprises par la première couche du MLP"
):
    """
    Visualise les poids des neurones de la première couche cachée.

    Pour MNIST :
        chaque neurone possède 784 poids ;
        on les retransforme en image 28x28.
    """

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    first_W = get_first_layer_as_pixels_by_neurons(W, image_shape)

    total_neurons = first_W.shape[1]
    n_neurons = min(n_neurons, total_neurons)

    # On prend les neurones avec les poids les plus marqués.
    norms = np.linalg.norm(first_W, axis=0)
    selected_neurons = np.argsort(norms)[-n_neurons:][::-1]

    n_cols = 5
    n_rows = math.ceil(n_neurons / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))
    axes = np.array(axes).reshape(-1)

    for plot_index, neuron_index in enumerate(selected_neurons):
        weights = first_W[:, neuron_index].reshape(image_shape)

        vmax = np.max(np.abs(weights))
        if vmax == 0:
            vmax = 1e-8

        axes[plot_index].imshow(weights, cmap="seismic", vmin=-vmax, vmax=vmax)
        axes[plot_index].set_title(f"Neurone {neuron_index}", fontsize=10)
        axes[plot_index].axis("off")

    for k in range(n_neurons, len(axes)):
        axes[k].axis("off")

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.show()


def visualize_shifted_vertical_features(
    W,
    image_shape,
    output_path,
    n_neurons=15,
    title="Exemples de features verticales ou décalées"
):
    """
    Essaie de repérer automatiquement des neurones dont les poids ressemblent
    à des traits verticaux.

    L'objectif n'est pas une preuve mathématique, mais une aide visuelle pour
    montrer l'idée de motif détecté à différents endroits.
    """

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    first_W = get_first_layer_as_pixels_by_neurons(W, image_shape)

    H, W_img = image_shape
    scores = []

    for neuron_index in range(first_W.shape[1]):
        img = first_W[:, neuron_index].reshape(H, W_img)

        col_energy = np.sum(np.abs(img), axis=0)
        row_energy = np.sum(np.abs(img), axis=1)

        vertical_score = np.max(col_energy) / (np.mean(col_energy) + 1e-8)
        horizontal_score = np.max(row_energy) / (np.mean(row_energy) + 1e-8)

        score = vertical_score - horizontal_score
        scores.append(score)

    n_neurons = min(n_neurons, first_W.shape[1])
    selected_neurons = np.argsort(scores)[-n_neurons:][::-1]

    n_cols = 5
    n_rows = math.ceil(n_neurons / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))
    axes = np.array(axes).reshape(-1)

    for plot_index, neuron_index in enumerate(selected_neurons):
        img = first_W[:, neuron_index].reshape(H, W_img)

        vmax = np.max(np.abs(img))
        if vmax == 0:
            vmax = 1e-8

        axes[plot_index].imshow(img, cmap="seismic", vmin=-vmax, vmax=vmax)
        axes[plot_index].set_title(f"Neurone {neuron_index}", fontsize=10)
        axes[plot_index].axis("off")

    for k in range(n_neurons, len(axes)):
        axes[k].axis("off")

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.show()


# ==========================================================
# 4. Visualisation des activations des couches cachées
# ==========================================================

def visualize_mlp_layer_activations(
    X_sample,
    y_sample,
    W,
    b,
    output_dir,
    hidden_activation="relu",
    max_neurons=64,
    title_prefix="Activations MLP"
):
    """
    Affiche les activations de chaque couche cachée pour une image donnée.

    Cela permet de montrer quels neurones s'allument dans chaque couche.
    """

    os.makedirs(output_dir, exist_ok=True)

    X_sample = X_sample.reshape(1, -1)

    forward = forward_mlp_with_activations(
        X_sample,
        W,
        b,
        hidden_activation=hidden_activation
    )

    activations = forward["activations"]

    if len(activations) <= 1:
        print("Aucune couche cachée détectée pour afficher les activations.")
        return

    for layer_index, layer_activation in enumerate(activations[:-1]):
        values = layer_activation[0]

        n = min(max_neurons, len(values))
        values = values[:n]

        side = math.ceil(math.sqrt(n))
        heatmap = np.zeros((side, side))
        heatmap.flat[:n] = values

        plt.figure(figsize=(7, 6))

        if sns is not None:
            sns.heatmap(heatmap, cmap="viridis", cbar=True)
        else:
            plt.imshow(heatmap, cmap="viridis")
            plt.colorbar()

        plt.title(
            f"{title_prefix} - couche cachée {layer_index + 1}\n"
            f"Image réelle : {y_sample}"
        )
        plt.xlabel("Neurones")
        plt.ylabel("Neurones")
        plt.tight_layout()

        save_path = os.path.join(
            output_dir,
            f"activation_couche_{layer_index + 1}.png"
        )

        plt.savefig(save_path, dpi=120)
        plt.show()


def visualize_input_and_mlp_prediction(
    X_sample,
    y_sample,
    W,
    b,
    image_shape,
    output_path,
    hidden_activation="relu",
    class_names=None
):
    """
    Affiche l'image donnée au MLP et la prédiction obtenue.
    """

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    X_input = X_sample.reshape(1, -1)

    forward = forward_mlp_with_activations(
        X_input,
        W,
        b,
        hidden_activation=hidden_activation
    )

    probabilities = forward["probabilities"][0]
    pred = int(np.argmax(probabilities))

    if class_names is None:
        class_names = [str(i) for i in range(len(probabilities))]

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(X_sample.reshape(image_shape), cmap="gray")
    plt.title(f"Image réelle : {class_names[int(y_sample)]}")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.bar(range(len(probabilities)), probabilities)
    plt.xticks(range(len(probabilities)), class_names)
    plt.title(f"Prédiction MLP : {class_names[pred]}")
    plt.xlabel("Classe")
    plt.ylabel("Probabilité")

    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.show()


# ==========================================================
# 5. Courbes cartésiennes loss / accuracy
# ==========================================================

def plot_mlp_learning_curves(resultats_mlp, output_path):
    """
    Trace les courbes d'apprentissage des MLP :
    - loss en fonction des epochs ;
    - accuracy en fonction des epochs si disponible.
    """

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)

    has_loss = False

    for model_name, result in resultats_mlp.items():
        losses = result.get("losses", None)

        if losses is not None and len(losses) > 0:
            has_loss = True
            plt.plot(range(1, len(losses) + 1), losses, marker="o", label=model_name)

    plt.title("Évolution de la loss des MLP")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)

    if has_loss:
        plt.legend(fontsize=8)
    else:
        plt.text(
            0.5,
            0.5,
            "Loss non disponible",
            ha="center",
            va="center",
            transform=plt.gca().transAxes
        )

    plt.subplot(1, 2, 2)

    has_accuracy = False

    for model_name, result in resultats_mlp.items():
        accuracies = result.get("accuracies", None)

        if accuracies is not None and len(accuracies) > 0:
            has_accuracy = True
            plt.plot(
                range(1, len(accuracies) + 1),
                accuracies,
                marker="o",
                label=model_name
            )

    plt.title("Évolution du taux de réussite des MLP")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True)

    if has_accuracy:
        plt.legend(fontsize=8)
    else:
        plt.text(
            0.5,
            0.5,
            "Accuracy non disponible\npendant l'entraînement",
            ha="center",
            va="center",
            transform=plt.gca().transAxes
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.show()


# ==========================================================
# 6. Heatmap des performances des modèles
# ==========================================================

def plot_model_performance_heatmap(resultat_lineaire, resultats_mlp, output_path):
    """
    Affiche une heatmap des accuracies train/test des modèles.
    """

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    model_names = ["Linéaire"]
    train_accs = [1 - resultat_lineaire["err_train"]]
    test_accs = [1 - resultat_lineaire["err_test"]]

    for model_name, result in resultats_mlp.items():
        model_names.append(model_name)
        train_accs.append(1 - result["err_train"])
        test_accs.append(1 - result["err_test"])

    data = np.array([train_accs, test_accs])

    plt.figure(figsize=(12, 4))

    if sns is not None:
        sns.heatmap(
            data,
            annot=True,
            fmt=".3f",
            cmap="YlGnBu",
            xticklabels=model_names,
            yticklabels=["Train accuracy", "Test accuracy"]
        )
    else:
        plt.imshow(data, cmap="YlGnBu")
        plt.colorbar()
        plt.xticks(range(len(model_names)), model_names, rotation=30, ha="right")
        plt.yticks([0, 1], ["Train accuracy", "Test accuracy"])

        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                plt.text(j, i, f"{data[i, j]:.3f}", ha="center", va="center")

    plt.title("Heatmap des performances des modèles")
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.show()


# ==========================================================
# 7. Radar chart / graphique polaire
# ==========================================================

def plot_model_radar_chart(resultat_lineaire, resultats_mlp, output_path):
    """
    Compare les modèles avec un graphique polaire.

    Axes :
    - Accuracy test
    - Accuracy train
    - Généralisation
    - Simplicité
    """

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    models = []

    models.append({
        "name": "Linéaire",
        "test_acc": 1 - resultat_lineaire["err_test"],
        "train_acc": 1 - resultat_lineaire["err_train"],
        "complexity": 1
    })

    for model_name, result in resultats_mlp.items():
        if "H=1" in model_name:
            complexity = 2
        elif "H=2" in model_name:
            complexity = 3
        else:
            complexity = 4

        models.append({
            "name": model_name,
            "test_acc": 1 - result["err_test"],
            "train_acc": 1 - result["err_train"],
            "complexity": complexity
        })

    labels = [
        "Accuracy test",
        "Accuracy train",
        "Généralisation",
        "Simplicité"
    ]

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)

    max_complexity = max(model["complexity"] for model in models)

    for model in models:
        test_acc = model["test_acc"]
        train_acc = model["train_acc"]

        generalization = 1 - abs(train_acc - test_acc)
        simplicity = 1 - ((model["complexity"] - 1) / max_complexity)

        values = [
            test_acc,
            train_acc,
            generalization,
            simplicity
        ]

        values += values[:1]

        ax.plot(angles, values, marker="o", label=model["name"])
        ax.fill(angles, values, alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)

    plt.title("Comparaison polaire des modèles")
    plt.legend(loc="upper right", bbox_to_anchor=(1.35, 1.10), fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.show()


# ==========================================================
# 8. Heatmap du tuning CNN
# ==========================================================

def plot_cnn_tuning_heatmap(results_cnn, output_path):
    """
    Affiche une heatmap du tuning CNN.

    results_cnn doit être une liste de dictionnaires :
    {
        "config": {...},
        "val_acc": ...
    }

    La heatmap utilise :
    - lignes : architecture channels
    - colonnes : dropout + learning rate
    - valeurs : validation accuracy
    """

    if results_cnn is None or len(results_cnn) == 0:
        print("Aucun résultat CNN à visualiser.")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    row_labels = []
    col_labels = []
    values = {}

    for item in results_cnn:
        config = item["config"]
        val_acc = item["val_acc"]

        row = str(config.get("channels", "channels?"))
        col = f"drop={config.get('dropout')} | lr={config.get('learning_rate')}"

        row_labels.append(row)
        col_labels.append(col)

        values[(row, col)] = val_acc

    row_labels = sorted(list(set(row_labels)))
    col_labels = sorted(list(set(col_labels)))

    matrix = np.full((len(row_labels), len(col_labels)), np.nan)

    for i, row in enumerate(row_labels):
        for j, col in enumerate(col_labels):
            matrix[i, j] = values.get((row, col), np.nan)

    plt.figure(figsize=(max(10, len(col_labels) * 2), max(5, len(row_labels) * 1.5)))

    if sns is not None:
        sns.heatmap(
            matrix,
            annot=True,
            fmt=".3f",
            cmap="YlGnBu",
            xticklabels=col_labels,
            yticklabels=row_labels
        )
    else:
        plt.imshow(matrix, cmap="YlGnBu")
        plt.colorbar()
        plt.xticks(range(len(col_labels)), col_labels, rotation=45, ha="right")
        plt.yticks(range(len(row_labels)), row_labels)

        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if not np.isnan(matrix[i, j]):
                    plt.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center")

    plt.title("Heatmap du tuning CNN - validation accuracy")
    plt.xlabel("Dropout et learning rate")
    plt.ylabel("Architecture CNN")
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.show()


# ==========================================================
# 9. Rapport visuel complet MNIST MLP
# ==========================================================

def generate_mnist_mlp_visual_report(
    X_te,
    y_te,
    resultat_lineaire,
    resultats_mlp,
    meilleur_nom,
    meilleur_modele,
    output_dir,
    hidden_activation="relu"
):
    """
    Génère toutes les visualisations avancées pour le MLP MNIST.
    """

    report_dir = os.path.join(output_dir, "visual_report_mlp")
    os.makedirs(report_dir, exist_ok=True)

    W = meilleur_modele["W"]
    b = meilleur_modele["b"]

    print_mlp_debug_shapes(W, b)

    image_shape = (28, 28)

    visualize_mlp_first_layer_features(
        W=W,
        image_shape=image_shape,
        output_path=os.path.join(report_dir, "features_premiere_couche_mlp.png"),
        n_neurons=25,
        title=f"Features apprises par la première couche - {meilleur_nom}"
    )

    visualize_shifted_vertical_features(
        W=W,
        image_shape=image_shape,
        output_path=os.path.join(report_dir, "features_verticales_decalees_mlp.png"),
        n_neurons=15,
        title="Exemples de motifs verticaux ou décalés appris par le MLP"
    )

    sample_index = 0

    try:
        visualize_input_and_mlp_prediction(
            X_sample=X_te[sample_index],
            y_sample=y_te[sample_index],
            W=W,
            b=b,
            image_shape=image_shape,
            output_path=os.path.join(report_dir, "image_et_prediction_mlp.png"),
            hidden_activation=hidden_activation,
            class_names=[str(i) for i in range(10)]
        )

        visualize_mlp_layer_activations(
            X_sample=X_te[sample_index],
            y_sample=y_te[sample_index],
            W=W,
            b=b,
            output_dir=os.path.join(report_dir, "activations_par_couche"),
            hidden_activation=hidden_activation,
            max_neurons=64,
            title_prefix=f"Activations du {meilleur_nom}"
        )

    except Exception as error:
        print("\nAttention : les activations MLP n'ont pas pu être recalculées.")
        print("Les visualisations des poids, courbes, heatmaps et radar sont quand même générées.")
        print(f"Détail : {type(error).__name__}: {error}")

    plot_mlp_learning_curves(
        resultats_mlp=resultats_mlp,
        output_path=os.path.join(report_dir, "courbes_apprentissage_mlp.png")
    )

    plot_model_performance_heatmap(
        resultat_lineaire=resultat_lineaire,
        resultats_mlp=resultats_mlp,
        output_path=os.path.join(report_dir, "heatmap_performances_modeles.png")
    )

    plot_model_radar_chart(
        resultat_lineaire=resultat_lineaire,
        resultats_mlp=resultats_mlp,
        output_path=os.path.join(report_dir, "radar_comparaison_modeles.png")
    )

    print("\n=== Rapport visuel MLP généré ===")
    print(f"Dossier : {report_dir}")

    return report_dir