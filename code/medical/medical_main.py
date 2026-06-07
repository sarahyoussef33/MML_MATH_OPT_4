import sys
import os
import pandas as pd

# Permet d'importer les dossiers frères depuis code/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from commonFunctions.LinearModel import train_linear
from commonFunctions.LayerModel import train_mlp_general
from commonFunctions.predictionFunction import predict_linear, predict_mlp_general

from medicalFunctions import (
    load_medical_metadata,
    build_medical_dataset,
    split_medical_dataset,
    flatten_medical_images
)

from medical_cnn import train_medical_cnn, train_dual_view_cnn

from analyse_results import (
    compute_binary_metrics,
    print_metrics,
    plot_confusion_matrix,
    plot_loss_curve,
    plot_accuracy_curve,
    plot_train_test_curves,
    print_final_comparison,
    discuss_medical_errors
)
import subprocess
import sys

# Force l'installation de scikit-learn si absent
try:
    import sklearn
except ImportError:
    print("Installation de scikit-learn en cours...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn"])
    import sklearn
    print("Installation réussie.")
# ==========================================================
# 1. Modèle linéaire médical
# ==========================================================

def run_linear_medical_model(X_train_flat, y_train, X_test_flat, y_test):
    print("\n=== Entraînement modèle linéaire médical ===")

    A, b, losses = train_linear(
        X_train_flat,
        y_train,
        epochs=10,
        learning_rate=0.0005
    )

    y_pred = predict_linear(X_test_flat, A, b)
    metrics = compute_binary_metrics(y_test, y_pred)

    plot_loss_curve(
        losses,
        title="Loss - modèle linéaire médical",
        save_path="loss_lineaire_medical.png"
    )

    return metrics


# ==========================================================
# 2. MLP médical
# ==========================================================

def run_mlp_medical_model(X_train_flat, y_train, X_test_flat, y_test):
    print("\n=== Entraînement MLP médical ===")

    W, b, losses, accuracies = train_mlp_general(
        X_train_flat,
        y_train,
        hidden_layers_sizes=[128],
        epochs=10,
        learning_rate=0.0005
    )

    y_pred = predict_mlp_general(X_test_flat, W, b)
    metrics = compute_binary_metrics(y_test, y_pred)

    plot_loss_curve(
        losses,
        title="Loss - MLP médical",
        save_path="loss_mlp_medical.png"
    )

    plot_accuracy_curve(
        accuracies,
        title="Accuracy train - MLP médical",
        save_path="accuracy_mlp_medical.png"
    )

    return metrics


# ==========================================================
# 3. CNN médical
# ==========================================================

def run_cnn_medical_model(X_cc_train, X_mlo_train, y_train,
                          X_cc_test,  X_mlo_test,  y_test):
    print("\n=== Entraînement CNN dual-view médical (CC + MLO) ===")

    model_cnn, y_pred, losses, train_accs, test_accs = train_dual_view_cnn(
        X_cc_train, X_mlo_train, y_train,
        X_cc_test,  X_mlo_test,  y_test,
        epochs=20,
        batch_size=16,
        learning_rate=0.0005
    )

    metrics = compute_binary_metrics(y_test, y_pred)

    plot_loss_curve(
        losses,
        title="Loss - CNN dual-view médical",
        save_path="loss_cnn_medical.png"
    )

    plot_train_test_curves(
        train_accs, test_accs,
        ylabel="Accuracy",
        title="Accuracy train/test - CNN dual-view médical",
        save_path="accuracy_cnn_medical.png"
    )

    plot_confusion_matrix(
        metrics["confusion_matrix"],
        title="Matrice de confusion - CNN dual-view médical",
        save_path="confusion_cnn_medical.png"
    )

    return model_cnn, metrics


# ==========================================================
# 4. Tuning CNN optionnel
# ==========================================================

def tune_cnn_hyperparameters(X_train, y_train, X_test, y_test):
    """
    Fonction optionnelle.
    À utiliser plus tard si vous voulez comparer plusieurs hyperparamètres.
    """

    configs = [
        {"epochs": 3, "batch_size": 16, "learning_rate": 0.001},
        {"epochs": 5, "batch_size": 16, "learning_rate": 0.001},
        {"epochs": 8, "batch_size": 16, "learning_rate": 0.001},
        {"epochs": 3, "batch_size": 32, "learning_rate": 0.001},
        {"epochs": 5, "batch_size": 32, "learning_rate": 0.001},
        {"epochs": 8, "batch_size": 32, "learning_rate": 0.001},
        {"epochs": 3, "batch_size": 16, "learning_rate": 0.0005},
        {"epochs": 5, "batch_size": 16, "learning_rate": 0.0005},
        {"epochs": 8, "batch_size": 16, "learning_rate": 0.0005},
        {"epochs": 3, "batch_size": 32, "learning_rate": 0.0005},
        {"epochs": 5, "batch_size": 32, "learning_rate": 0.0005},
        {"epochs": 8, "batch_size": 32, "learning_rate": 0.0005},
    ]

    tuning_results = []
    best_model = None
    best_metrics = None
    best_config = None

    for config in configs:
        print("\n" + "=" * 70)
        print("TEST CONFIG CNN :", config)
        print("=" * 70)

        model, y_pred = train_medical_cnn(
            X_train,
            y_train,
            X_test,
            y_test,
            epochs=config["epochs"],
            batch_size=config["batch_size"],
            learning_rate=config["learning_rate"]
        )

        metrics = compute_binary_metrics(y_test, y_pred)

        TN, FP, FN, TP = metrics["confusion_matrix"].ravel()

        tuning_results.append({
            "epochs": config["epochs"],
            "batch_size": config["batch_size"],
            "learning_rate": config["learning_rate"],
            "accuracy": metrics["accuracy"],
            "error_rate": metrics["error_rate"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "TN": TN,
            "FP": FP,
            "FN": FN,
            "TP": TP
        })

        print_metrics("CNN - config testée", metrics)

        if best_metrics is None:
            best_model = model
            best_metrics = metrics
            best_config = config
        elif metrics["f1"] > best_metrics["f1"]:
            best_model = model
            best_metrics = metrics
            best_config = config
        elif metrics["f1"] == best_metrics["f1"] and metrics["recall"] > best_metrics["recall"]:
            best_model = model
            best_metrics = metrics
            best_config = config

    results_df = pd.DataFrame(tuning_results)
    results_df = results_df.sort_values(by=["f1", "recall"], ascending=False)

    print("\n" + "=" * 90)
    print("RÉSULTATS COMPLETS DU TUNING CNN")
    print("=" * 90)
    print(results_df)

    results_df.to_csv("medical_cnn_hyperparameter_tuning.csv", index=False)

    print("\nMeilleure configuration CNN :")
    print(best_config)

    print_metrics("Meilleur CNN", best_metrics)

    return best_model, best_metrics, best_config, results_df


# ==========================================================
# 5. Pipeline principal
# ==========================================================

def run_medical_pipeline():
    """
    Pipeline adapté pour l'environnement Kaggle.
    """
    # 1. Détection automatique de l'environnement (Kaggle ou local)
    KAGGLE_DIR = "/kaggle/input/cbis-ddsm-breast-cancer-image-dataset"
    LOCAL_DIR  = "C:/Users/melin/Documents/maths pour ML/projet rendu juin/Projet ML version finale/data"

    if os.path.exists(KAGGLE_DIR):
        image_root = KAGGLE_DIR
        print("Exécution sur Kaggle...")
    elif os.path.exists(LOCAL_DIR):
        image_root = os.path.abspath(LOCAL_DIR)
        print("Exécution en local...")
    else:
        raise FileNotFoundError(
            "Dataset introuvable.\n"
            f"  Kaggle : {KAGGLE_DIR}\n"
            f"  Local  : {os.path.abspath(LOCAL_DIR)}\n"
        )

    csv_path = os.path.join(image_root, "csv", "mass_case_description_train_set.csv")
    print("CSV existe ?", os.path.exists(csv_path))

    # 2. Chargement des métadonnées
    df_metadata = load_medical_metadata(csv_path)

    # 3. Construction du dataset — tout le dataset, sans limite
    X_cc, X_mlo, y = build_medical_dataset(
        df_metadata,
        image_root=image_root,
        target_size=(256, 256),
    )

    if len(y) == 0:
        raise ValueError("Aucune paire CC+MLO trouvée. Vérifiez les chemins.")

    # 4. Split — indices partagés entre CC et MLO
    (X_cc_train, X_mlo_train, y_train,
     X_cc_test,  X_mlo_test,  y_test) = split_medical_dataset(X_cc, X_mlo, y)

    # 5. Aplatissement CC+MLO concaténés pour modèles vectoriels
    X_train_flat = flatten_medical_images(X_cc_train, X_mlo_train)
    X_test_flat  = flatten_medical_images(X_cc_test,  X_mlo_test)

    metrics_linear = run_linear_medical_model(X_train_flat, y_train, X_test_flat, y_test)
    metrics_mlp    = run_mlp_medical_model(X_train_flat, y_train, X_test_flat, y_test)
    model_cnn, metrics_cnn = run_cnn_medical_model(
        X_cc_train, X_mlo_train, y_train,
        X_cc_test,  X_mlo_test,  y_test
    )

    print_final_comparison({
        "Linéaire": metrics_linear,
        "MLP":      metrics_mlp,
        "CNN":      metrics_cnn,
    })
    discuss_medical_errors(metrics_cnn["confusion_matrix"])

if __name__ == "__main__":
    run_medical_pipeline()