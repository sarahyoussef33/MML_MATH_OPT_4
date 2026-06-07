"""
Pipeline CIFAR-10 pour les modèles vectoriels linéaire et MLP,
avec ajout d'une expérience CNN, d'un hyperparameter tuning
et d'une visualisation des activations des couches convolutionnelles.
"""

import os
import sys

import numpy as np
from torchvision import datasets


# ==========================================================
# 0. Configuration des chemins
# ==========================================================

CURRENT_DIR = os.path.dirname(__file__)
PROJECT_CODE_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))

if PROJECT_CODE_DIR not in sys.path:
    sys.path.append(PROJECT_CODE_DIR)


from commonFunctions.LinearModel import train_linear
from commonFunctions.LayerModel import train_mlp_general
from commonFunctions.predictionFunction import predict_linear, predict_mlp_general

from commonFunctions.CNNModel import (
    create_torch_loaders,
    run_cnn_hyperparameter_tuning,
    show_original_images,
    show_layer_activations,
    show_cnn_predictions
)
from commonFunctions.visualsReports import (
    plot_model_performance_heatmap,
    plot_model_radar_chart
)
try:
    from cifarFunctions import (
        normalize_images,
        prepare_gray_images,
        prepare_rgb_images,
        compute_error_rate
    )
except ModuleNotFoundError:
    from cifar.cifarFunctions import (
        normalize_images,
        prepare_gray_images,
        prepare_rgb_images,
        compute_error_rate
    )


# ==========================================================
# 1. Chargement des données CIFAR-10
# ==========================================================

def load_cifar10(data_root=None):
    """
    Entrée :
        data_root : dossier des données, optionnel.

    Sortie :
        X_train, y_train, X_test, y_test.

    Description :
        Charge CIFAR-10 avec torchvision et renvoie les tableaux NumPy.
    """

    if data_root is None:
        base_dir = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
        data_root = os.path.join(base_dir, "data")

    print("Chargement CIFAR-10...")

    train_dataset = datasets.CIFAR10(
        root=data_root,
        train=True,
        download=True
    )

    test_dataset = datasets.CIFAR10(
        root=data_root,
        train=False,
        download=True
    )

    X_train = np.array([np.array(img) for img, label in train_dataset])
    y_train = np.array([label for img, label in train_dataset])

    X_test = np.array([np.array(img) for img, label in test_dataset])
    y_test = np.array([label for img, label in test_dataset])

    print("X_train :", X_train.shape)
    print("X_test  :", X_test.shape)
    print("y_train :", y_train.shape)
    print("y_test  :", y_test.shape)

    return X_train, y_train, X_test, y_test


# ==========================================================
# 2. Évaluation d'un modèle linéaire
# ==========================================================

def train_and_evaluate_linear(X_train, y_train, X_test, y_test, epochs, learning_rate):
    """
    Entrée :
        Données train/test, nombre d'epochs et learning rate.

    Sortie :
        Dictionnaire contenant modèle, prédictions, pertes et erreurs.

    Description :
        Entraîne un modèle linéaire puis mesure ses erreurs train et test.
    """

    A, b, losses = train_linear(
        X_train,
        y_train,
        epochs=epochs,
        learning_rate=learning_rate
    )

    pred_train = predict_linear(X_train, A, b)
    pred_test = predict_linear(X_test, A, b)

    err_train = compute_error_rate(y_train, pred_train)
    err_test = compute_error_rate(y_test, pred_test)

    return {
        "A": A,
        "b": b,
        "losses": losses,
        "pred_train": pred_train,
        "pred_test": pred_test,
        "err_train": err_train,
        "err_test": err_test
    }


# ==========================================================
# 3. Évaluation d'un MLP général
# ==========================================================

def train_and_evaluate_mlp(
    X_train,
    y_train,
    X_test,
    y_test,
    hidden_layers_sizes,
    epochs,
    learning_rate
):
    """
    Entrée :
        Données train/test, architecture, epochs et learning rate.

    Sortie :
        Dictionnaire contenant modèle, prédictions, pertes, accuracies et erreurs.

    Description :
        Entraîne un MLP général puis évalue ses performances.
    """

    W, b, losses, accuracies = train_mlp_general(
        X_train,
        y_train,
        hidden_layers_sizes=hidden_layers_sizes,
        epochs=epochs,
        learning_rate=learning_rate
    )

    pred_train = predict_mlp_general(X_train, W, b)
    pred_test = predict_mlp_general(X_test, W, b)

    err_train = compute_error_rate(y_train, pred_train)
    err_test = compute_error_rate(y_test, pred_test)

    return {
        "W": W,
        "b": b,
        "losses": losses,
        "accuracies": accuracies,
        "pred_train": pred_train,
        "pred_test": pred_test,
        "err_train": err_train,
        "err_test": err_test
    }


# ==========================================================
# 4. Expérience vectorielle complète : linéaire + MLP
# ==========================================================

def run_vector_experiment(
    X_train,
    y_train,
    X_test,
    y_test,
    architectures,
    epochs,
    learning_rate,
    experiment_name
):
    """
    Entrée :
        Données train/test, architectures et hyperparamètres.

    Sortie :
        Dictionnaire de résultats pour chaque modèle.

    Description :
        Lance une expérience complète avec modèle linéaire et MLP.
    """

    print("\n" + "=" * 60)
    print(experiment_name)
    print("=" * 60)

    results = {}

    print("\n=== Modèle linéaire ===")

    results["Linéaire"] = train_and_evaluate_linear(
        X_train,
        y_train,
        X_test,
        y_test,
        epochs=epochs,
        learning_rate=learning_rate
    )

    for model_name, hidden_layers_sizes in architectures.items():

        print(f"\n=== {model_name} ===")

        results[model_name] = train_and_evaluate_mlp(
            X_train,
            y_train,
            X_test,
            y_test,
            hidden_layers_sizes=hidden_layers_sizes,
            epochs=epochs,
            learning_rate=learning_rate
        )

    return results


# ==========================================================
# 5. Affichage des résultats
# ==========================================================

def print_results_table(title, results):
    """
    Entrée :
        title : titre du tableau ;
        results : résultats des modèles.

    Sortie :
        Aucune sortie retournée.

    Description :
        Affiche un tableau comparatif des erreurs train et test.
    """

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

    print(f"{'MODÈLE':<30} | {'ERR TRAIN':>10} | {'ERR TEST':>10}")
    print("-" * 65)

    for model_name, res in results.items():
        print(
            f"{model_name:<30} | "
            f"{res['err_train'] * 100:>9.2f}% | "
            f"{res['err_test'] * 100:>9.2f}%"
        )

    print("=" * 65)


def print_gray_rgb_comparison(results_gray, results_rgb):
    """
    Entrée :
        results_gray : résultats en niveaux de gris ;
        results_rgb : résultats en RGB.

    Sortie :
        Aucune sortie retournée.

    Description :
        Affiche la comparaison finale entre les représentations gris et RGB.
    """

    print("\n" + "=" * 70)
    print("COMPARAISON FINALE CIFAR-10 : GRIS VS RGB")
    print("=" * 70)

    print(f"{'MODÈLE':<30} | {'ERR TEST GRIS':>13} | {'ERR TEST RGB':>12}")
    print("-" * 70)

    for model_name in results_gray.keys():
        err_gray = results_gray[model_name]["err_test"]
        err_rgb = results_rgb[model_name]["err_test"]

        print(
            f"{model_name:<30} | "
            f"{err_gray * 100:>12.2f}% | "
            f"{err_rgb * 100:>11.2f}%"
        )

    print("=" * 70)


# ==========================================================
# 6. Expérience CNN CIFAR-10
# ==========================================================

def run_cnn_cifar_experiment(
    X_train_c,
    y_train_c,
    X_test_c,
    y_test_c,
    n_train,
    n_test,
    output_dir
):
    """
    Lance l'expérience CNN CIFAR-10 :
    - conservation de l'image en RGB ;
    - passage du format (N, 32, 32, 3) au format PyTorch (N, 3, 32, 32) ;
    - hyperparameter tuning ;
    - visualisation des images originales ;
    - visualisation des prédictions ;
    - visualisation des activations de chaque couche convolutionnelle.
    """

    print("\n" + "=" * 70)
    print("EXPÉRIENCE CNN CIFAR-10 : convolution + visualisation des couches")
    print("=" * 70)

    cnn_output_dir = os.path.join(output_dir, "cnn_cifar")
    os.makedirs(cnn_output_dir, exist_ok=True)

    # CIFAR est initialement au format (N, 32, 32, 3).
    # PyTorch attend le format (N, 3, 32, 32).
    X_train_cnn = np.transpose(X_train_c[:n_train], (0, 3, 1, 2))
    X_test_cnn = np.transpose(X_test_c[:n_test], (0, 3, 1, 2))

    y_train_cnn = y_train_c[:n_train]
    y_test_cnn = y_test_c[:n_test]

    train_loader_cnn, val_loader_cnn, test_loader_cnn = create_torch_loaders(
        X_train_cnn,
        y_train_cnn,
        X_test_cnn,
        y_test_cnn,
        image_shape=(3, 32, 32),
        batch_size=64
    )

    class_names_cifar = [
        "airplane",
        "automobile",
        "bird",
        "cat",
        "deer",
        "dog",
        "frog",
        "horse",
        "ship",
        "truck"
    ]

    show_original_images(
        train_loader_cnn,
        class_names_cifar,
        output_path=os.path.join(cnn_output_dir, "images_originales_cifar.png")
    )

    best_cnn_cifar, best_config_cifar, results_cnn_cifar, test_acc_cifar = run_cnn_hyperparameter_tuning(
        train_loader=train_loader_cnn,
        val_loader=val_loader_cnn,
        test_loader=test_loader_cnn,
        in_channels=3,
        image_size=32,
        dataset_name="cifar",
        output_dir=cnn_output_dir
    )

    show_cnn_predictions(
        best_cnn_cifar,
        test_loader_cnn,
        class_names_cifar,
        output_path=os.path.join(cnn_output_dir, "predictions_cnn_cifar.png")
    )

    show_layer_activations(
        best_cnn_cifar,
        test_loader_cnn,
        output_dir=os.path.join(cnn_output_dir, "activations"),
        max_filters=8
    )

    print("\n=== Conclusion CNN CIFAR-10 ===")
    print("Le CNN conserve la structure spatiale de l'image, contrairement au modèle linéaire et au MLP vectorisé.")
    print("Les premières couches lisent surtout des contours, des contrastes et des textures simples.")
    print("Les couches plus profondes combinent ces informations pour reconnaître des formes plus complexes.")
    print(f"Meilleure configuration CNN CIFAR : {best_config_cifar}")
    print(f"Accuracy test CNN CIFAR : {test_acc_cifar * 100:.2f}%")

    return {
        "best_model": best_cnn_cifar,
        "best_config": best_config_cifar,
        "results": results_cnn_cifar,
        "test_acc": test_acc_cifar
    }


# ==========================================================
# 7. Pipeline principal CIFAR-10 vectorisé + CNN
# ==========================================================

def run_cifar_vector_pipeline():
    """
    Entrée :
        Aucune entrée directe.

    Sortie :
        results_gray, results_rgb, results_cnn.

    Description :
        Exécute le pipeline CIFAR-10 complet :
        - modèle linéaire et MLP sur images en niveaux de gris ;
        - modèle linéaire et MLP sur images RGB vectorisées ;
        - comparaison gris/RGB ;
        - CNN sur images RGB ;
        - visualisation des couches convolutionnelles.
    """

    X_train_c, y_train_c, X_test_c, y_test_c = load_cifar10()

    X_train_c = normalize_images(X_train_c)
    X_test_c = normalize_images(X_test_c)

    print("\nAprès normalisation :")
    print("Min pixel :", X_train_c.min())
    print("Max pixel :", X_train_c.max())

    epochs = 5
    learning_rate = 0.01

    n_train = 10000
    n_test = 2000

    architectures = {
        "MLP H=1 [64]": [64],
        "MLP H=2 [128, 64]": [128, 64]
    }

    output_dir = os.path.join(CURRENT_DIR, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    # ======================================================
    # 7.1 CIFAR-10 en niveaux de gris
    # ======================================================

    X_train_gray = prepare_gray_images(X_train_c)
    X_test_gray = prepare_gray_images(X_test_c)

    X_tr_gray = X_train_gray[:n_train]
    y_tr_gray = y_train_c[:n_train]

    X_te_gray = X_test_gray[:n_test]
    y_te_gray = y_test_c[:n_test]

    results_gray = run_vector_experiment(
        X_tr_gray,
        y_tr_gray,
        X_te_gray,
        y_te_gray,
        architectures=architectures,
        epochs=epochs,
        learning_rate=learning_rate,
        experiment_name="7.1 CIFAR-10 EN NIVEAUX DE GRIS"
    )

    print_results_table("RÉSULTATS CIFAR-10 GRIS", results_gray)

    # ======================================================
    # 7.2 CIFAR-10 RGB vectorisé
    # ======================================================

    X_train_rgb = prepare_rgb_images(X_train_c)
    X_test_rgb = prepare_rgb_images(X_test_c)

    X_tr_rgb = X_train_rgb[:n_train]
    y_tr_rgb = y_train_c[:n_train]

    X_te_rgb = X_test_rgb[:n_test]
    y_te_rgb = y_test_c[:n_test]

    results_rgb = run_vector_experiment(
        X_tr_rgb,
        y_tr_rgb,
        X_te_rgb,
        y_te_rgb,
        architectures=architectures,
        epochs=epochs,
        learning_rate=learning_rate,
        experiment_name="7.2 CIFAR-10 RGB VECTORISÉ"
    )

    print_results_table("RÉSULTATS CIFAR-10 RGB", results_rgb)

    # ======================================================
    # 7.3 Comparaison finale gris/RGB
    # ======================================================

    print_gray_rgb_comparison(results_gray, results_rgb)
    # ======================================================
    # Visualisations globales CIFAR : heatmap et radar
    # ======================================================

    pseudo_resultat_lineaire = results_rgb["Linéaire"]

    pseudo_resultats_mlp = {
        model_name: result
        for model_name, result in results_rgb.items()
        if model_name != "Linéaire"
    }

    plot_model_performance_heatmap(
        resultat_lineaire={
            "err_train": pseudo_resultat_lineaire["err_train"],
            "err_test": pseudo_resultat_lineaire["err_test"]
        },
        resultats_mlp=pseudo_resultats_mlp,
        output_path=os.path.join(output_dir, "heatmap_performances_cifar_rgb.png")
    )

    plot_model_radar_chart(
        resultat_lineaire={
            "err_train": pseudo_resultat_lineaire["err_train"],
            "err_test": pseudo_resultat_lineaire["err_test"]
        },
        resultats_mlp=pseudo_resultats_mlp,
        output_path=os.path.join(output_dir, "radar_comparaison_cifar_rgb.png")
    )
    # ======================================================
    # 7.4 CNN CIFAR-10 RGB
    # ======================================================

    results_cnn = run_cnn_cifar_experiment(
        X_train_c=X_train_c,
        y_train_c=y_train_c,
        X_test_c=X_test_c,
        y_test_c=y_test_c,
        n_train=n_train,
        n_test=n_test,
        output_dir=output_dir
    )

    return results_gray, results_rgb, results_cnn


# ==========================================================
# 8. Main
# ==========================================================

if __name__ == "__main__":
    results_gray, results_rgb, results_cnn = run_cifar_vector_pipeline()