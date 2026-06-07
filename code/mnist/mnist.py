"""
Script principal des expériences MNIST.

Ce fichier entraîne :
- un modèle linéaire ;
- plusieurs MLP avec différents nombres de couches cachées ;
- un tuning d'architecture MLP ;
- compare les erreurs train/test ;
- affiche des exemples mal classés ;
- génère une projection PCA 2D ;
- génère un rapport visuel du MLP ;
- entraîne un CNN ;
- effectue un hyperparameter tuning du CNN ;
- visualise les images lues par chaque couche convolutionnelle.
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

try:
    import seaborn as sns
except ImportError:
    sns = None

try:
    from IPython.display import Image, display
except ImportError:
    Image = None
    display = None


# ==========================================================
# 0. Configuration des chemins
# ==========================================================

CURRENT_DIR = os.path.dirname(__file__)
PROJECT_CODE_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))

if PROJECT_CODE_DIR not in sys.path:
    sys.path.append(PROJECT_CODE_DIR)


from commonFunctions.predictionFunction import predict_linear, predict_mlp_general
from commonFunctions.LinearModel import train_linear
from commonFunctions.LayerModel import train_mlp_general

from commonFunctions.CNNModel import (
    create_torch_loaders,
    run_cnn_hyperparameter_tuning,
    show_original_images,
    show_layer_activations,
    show_cnn_predictions
)

from commonFunctions.visualsReports import generate_mnist_mlp_visual_report

from mnistFunctions import charger_mnist


# ==========================================================
# 1. Préparation du dataset MNIST
# ==========================================================

def prepare_mnist_dataset(max_files=None):
    """
    Charge MNIST, puis sépare les données en train/test.
    """

    coords = (300, 200, 1730, 975)

    base_dir = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
    data_dir = os.path.join(base_dir, "data")

    X, y = charger_mnist(data_dir, coords, max_files=max_files)

    if len(X) == 0:
        raise ValueError("Aucune image MNIST n'a été chargée.")

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


# ==========================================================
# 2. Entraînement du modèle linéaire
# ==========================================================

def run_linear_model(X_tr, y_tr, X_te, y_te):
    """
    Entraîne et évalue le modèle linéaire.
    """

    print("=== Entraînement modèle linéaire ===")

    A_lin, b_lin, losses_lin = train_linear(
        X_tr,
        y_tr,
        epochs=10,
        learning_rate=0.01
    )

    preds_train_lin = predict_linear(X_tr, A_lin, b_lin)
    preds_test_lin = predict_linear(X_te, A_lin, b_lin)

    err_train_lin = 1 - np.mean(preds_train_lin == y_tr)
    err_test_lin = 1 - np.mean(preds_test_lin == y_te)

    return {
        "A": A_lin,
        "b": b_lin,
        "losses": losses_lin,
        "preds_train": preds_train_lin,
        "preds_test": preds_test_lin,
        "err_train": err_train_lin,
        "err_test": err_test_lin
    }


# ==========================================================
# 3. Entraînement des MLP de base
# ==========================================================

def run_mlp_models(X_tr, y_tr, X_te, y_te):
    """
    Entraîne plusieurs MLP de base et retourne leurs résultats.
    """

    architectures = {
        "MLP H=1 [64]": [64],
        "MLP H=2 [128, 64]": [128, 64],
        "MLP H=3 [256, 128, 64]": [256, 128, 64]
    }

    resultats = {}

    for nom_modele, hidden_layers_sizes in architectures.items():

        print(f"\n=== Entraînement {nom_modele} ===")

        W, b, losses, accuracies = train_mlp_general(
            X_tr,
            y_tr,
            hidden_layers_sizes=hidden_layers_sizes,
            epochs=10,
            learning_rate=0.01
        )

        preds_train = predict_mlp_general(X_tr, W, b)
        preds_test = predict_mlp_general(X_te, W, b)

        err_train = 1 - np.mean(preds_train == y_tr)
        err_test = 1 - np.mean(preds_test == y_te)

        resultats[nom_modele] = {
            "W": W,
            "b": b,
            "losses": losses,
            "accuracies": accuracies,
            "preds_train": preds_train,
            "preds_test": preds_test,
            "err_train": err_train,
            "err_test": err_test,
            "hidden_layers_sizes": hidden_layers_sizes
        }

    return resultats


# ==========================================================
# 4. Tuning d'architecture MLP
# ==========================================================

def run_mlp_architecture_tuning(X_tr, y_tr, X_te, y_te):
    """
    Teste plusieurs architectures MLP afin de chercher une structure plus intéressante.

    On teste :
    - des puissances de 2 classiques ;
    - des tailles intermédiaires non puissances de 2 ;
    - des réseaux peu profonds ;
    - des réseaux plus profonds.
    """

    print("\n" + "=" * 70)
    print("TUNING ARCHITECTURE MLP MNIST")
    print("=" * 70)

    architectures = {
        # Une seule couche cachée
        "MLP tuning [32]": [32],
        "MLP tuning [64]": [64],
        "MLP tuning [96]": [96],
        "MLP tuning [128]": [128],

        # Deux couches cachées
        "MLP tuning [64, 32]": [64, 32],
        "MLP tuning [96, 48]": [96, 48],
        "MLP tuning [128, 64]": [128, 64],
        "MLP tuning [160, 80]": [160, 80],

        # Trois couches cachées
        "MLP tuning [128, 96, 64]": [128, 96, 64],
        "MLP tuning [256, 128, 64]": [256, 128, 64],

        # Quatre couches cachées
        "MLP tuning [192, 128, 64, 32]": [192, 128, 64, 32],
    }

    results = {}

    for model_name, hidden_layers_sizes in architectures.items():

        print("\n" + "-" * 70)
        print(f"Test architecture : {model_name}")
        print("-" * 70)

        W, b, losses, accuracies = train_mlp_general(
            X_tr,
            y_tr,
            hidden_layers_sizes=hidden_layers_sizes,
            epochs=8,
            learning_rate=0.01
        )

        preds_train = predict_mlp_general(X_tr, W, b)
        preds_test = predict_mlp_general(X_te, W, b)

        err_train = 1 - np.mean(preds_train == y_tr)
        err_test = 1 - np.mean(preds_test == y_te)

        results[model_name] = {
            "W": W,
            "b": b,
            "losses": losses,
            "accuracies": accuracies,
            "preds_train": preds_train,
            "preds_test": preds_test,
            "err_train": err_train,
            "err_test": err_test,
            "hidden_layers_sizes": hidden_layers_sizes
        }

        print(f"Erreur train : {err_train * 100:.2f}%")
        print(f"Erreur test  : {err_test * 100:.2f}%")

    best_name = min(results, key=lambda name: results[name]["err_test"])
    best_model = results[best_name]

    print("\n" + "=" * 70)
    print("MEILLEURE ARCHITECTURE MLP TROUVÉE")
    print("=" * 70)
    print(f"Modèle : {best_name}")
    print(f"Architecture : {best_model['hidden_layers_sizes']}")
    print(f"Erreur train : {best_model['err_train'] * 100:.2f}%")
    print(f"Erreur test  : {best_model['err_test'] * 100:.2f}%")

    return results, best_name, best_model


def print_mlp_architecture_tuning_table(results):
    """
    Affiche un tableau comparatif des architectures MLP testées.
    """

    print("\n" + "=" * 85)
    print("TABLEAU DU TUNING D'ARCHITECTURE MLP")
    print("=" * 85)

    print(f"{'ARCHITECTURE':<40} | {'ERR TRAIN':>10} | {'ERR TEST':>10}")
    print("-" * 85)

    sorted_results = sorted(
        results.items(),
        key=lambda item: item[1]["err_test"]
    )

    for model_name, result in sorted_results:
        print(
            f"{model_name:<40} | "
            f"{result['err_train'] * 100:>9.2f}% | "
            f"{result['err_test'] * 100:>9.2f}%"
        )

    print("=" * 85)


# ==========================================================
# 5. Tableau comparatif
# ==========================================================

def print_comparison_table(resultat_lineaire, resultats_mlp):
    """
    Affiche un tableau comparatif des erreurs train/test.
    """

    print("\n" + "=" * 60)
    print(f"{'MODÈLE':<30} | {'ERR TRAIN':>10} | {'ERR TEST':>9}")
    print("-" * 60)

    print(
        f"{'Linéaire':<30} | "
        f"{resultat_lineaire['err_train'] * 100:>9.2f}% | "
        f"{resultat_lineaire['err_test'] * 100:>8.2f}%"
    )

    for nom_modele, res in resultats_mlp.items():
        print(
            f"{nom_modele:<30} | "
            f"{res['err_train'] * 100:>9.2f}% | "
            f"{res['err_test'] * 100:>8.2f}%"
        )

    print("=" * 60)


# ==========================================================
# 6. Sélection du meilleur MLP
# ==========================================================

def select_best_mlp(resultats_mlp):
    """
    Sélectionne le MLP ayant la plus faible erreur test.
    """

    meilleur_nom = min(resultats_mlp, key=lambda nom: resultats_mlp[nom]["err_test"])
    meilleur_modele = resultats_mlp[meilleur_nom]

    print(f"\nMeilleur modèle MLP : {meilleur_nom}")
    print(f"Erreur test : {meilleur_modele['err_test'] * 100:.2f}%")

    return meilleur_nom, meilleur_modele


# ==========================================================
# 7. Analyse des erreurs
# ==========================================================

def collect_classification_errors(X_te, y_te, preds_test):
    """
    Identifie les images mal classées.
    """

    erreurs = []

    for i in range(len(X_te)):
        if preds_test[i] != y_te[i]:
            erreurs.append({
                "image": X_te[i],
                "vraie_classe": y_te[i],
                "classe_predite": preds_test[i]
            })

    return erreurs


def save_misclassified_images(erreurs, meilleur_nom, output_path):
    """
    Sauvegarde une figure contenant quelques images mal classées.
    """

    nb_erreurs_affichees = min(10, len(erreurs))

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    axes = axes.flatten()

    for k in range(nb_erreurs_affichees):
        img = erreurs[k]["image"].reshape(28, 28)
        true = erreurs[k]["vraie_classe"]
        pred = erreurs[k]["classe_predite"]

        axes[k].imshow(img, cmap="gray")
        axes[k].set_title(f"Vrai: {true} | Prédit: {pred}", fontsize=9)
        axes[k].axis("off")

    for k in range(nb_erreurs_affichees, len(axes)):
        axes[k].axis("off")

    plt.suptitle(f"Exemples mal classés ({meilleur_nom})", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=100)
    plt.close()


# ==========================================================
# 8. Représentation PCA 2D
# ==========================================================

def save_pca_visualization(X_te, y_te, preds_test_best, meilleur_nom, output_path):
    """
    Génère et sauvegarde une visualisation PCA 2D des données de test.
    """

    print("Génération de la représentation 2D PCA...")

    n_viz = min(2000, len(X_te))

    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X_te[:n_viz])

    y_viz = y_te[:n_viz]
    pred_viz = preds_test_best[:n_viz]

    mal_classes = pred_viz != y_viz

    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    fig, ax = plt.subplots(figsize=(10, 8))

    for c in range(10):
        mask = y_viz == c

        ax.scatter(
            X_2d[mask, 0],
            X_2d[mask, 1],
            color=colors[c],
            label=str(c),
            s=10,
            alpha=0.5
        )

    ax.scatter(
        X_2d[mal_classes, 0],
        X_2d[mal_classes, 1],
        edgecolors="black",
        facecolors="none",
        s=30,
        linewidths=0.8,
        label="Mal classé"
    )

    ax.set_title(f"Projection PCA 2D des images de test — {meilleur_nom}")
    ax.set_xlabel("Composante principale 1")
    ax.set_ylabel("Composante principale 2")
    ax.legend(loc="upper right", fontsize=8, ncol=2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=100)
    plt.close()


# ==========================================================
# 9. Matrice de confusion
# ==========================================================

def display_confusion_matrix(y_true, y_pred, meilleur_nom):
    """
    Affiche la matrice de confusion du meilleur MLP.
    """

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))

    if sns is not None:
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    else:
        plt.imshow(cm)
        plt.colorbar()

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.title(f"Matrice de confusion ({meilleur_nom})")
    plt.xlabel("Prédit")
    plt.ylabel("Réel")
    plt.show()


# ==========================================================
# 10. Discussion finale automatique
# ==========================================================

def print_final_discussion(resultat_lineaire, resultats_mlp, meilleur_nom):
    """
    Affiche une discussion automatique des résultats.
    """

    print("\n=== Discussion finale ===")
    print(
        f"Le modèle linéaire atteint "
        f"{resultat_lineaire['err_test'] * 100:.2f}% d'erreur sur le test."
    )

    for nom_modele, res in resultats_mlp.items():
        print(f"{nom_modele} atteint {res['err_test'] * 100:.2f}% d'erreur sur le test.")

    print(f"\nLe meilleur modèle parmi les MLP testés est : {meilleur_nom}.")
    print("Les couches cachées permettent au réseau de construire des représentations non linéaires.")
    print("Cela explique généralement pourquoi les MLP dépassent le modèle linéaire sur MNIST.")
    print("Cependant, ces modèles restent limités pour des images plus complexes comme CIFAR-10 ou les images médicales.")


# ==========================================================
# 11. Affichage des images sauvegardées
# ==========================================================

def display_saved_image(image_path, title):
    """
    Affiche une image sauvegardée si le script est lancé dans un notebook.
    """

    print(title)

    if display is not None and Image is not None:
        display(Image(filename=image_path))
    else:
        print(f"Image sauvegardée ici : {image_path}")


# ==========================================================
# 12. Expérience CNN MNIST
# ==========================================================

def run_cnn_mnist_experiment(X_tr, y_tr, X_te, y_te, output_dir):
    """
    Lance :
    - la création des DataLoader PyTorch ;
    - l'affichage d'images MNIST ;
    - l'hyperparameter tuning du CNN ;
    - l'affichage des prédictions ;
    - la visualisation des activations des couches convolutionnelles.
    """

    print("\n" + "=" * 70)
    print("EXPÉRIENCE CNN MNIST : convolution + visualisation des couches")
    print("=" * 70)

    cnn_output_dir = os.path.join(output_dir, "cnn_mnist")
    os.makedirs(cnn_output_dir, exist_ok=True)

    train_loader_cnn, val_loader_cnn, test_loader_cnn = create_torch_loaders(
        X_tr,
        y_tr,
        X_te,
        y_te,
        image_shape=(1, 28, 28),
        batch_size=64
    )

    class_names_mnist = [str(i) for i in range(10)]

    show_original_images(
        train_loader_cnn,
        class_names_mnist,
        output_path=os.path.join(cnn_output_dir, "images_originales_mnist.png")
    )

    best_cnn_mnist, best_config_mnist, results_cnn_mnist, test_acc_mnist = run_cnn_hyperparameter_tuning(
        train_loader=train_loader_cnn,
        val_loader=val_loader_cnn,
        test_loader=test_loader_cnn,
        in_channels=1,
        image_size=28,
        dataset_name="mnist",
        output_dir=cnn_output_dir
    )

    show_cnn_predictions(
        best_cnn_mnist,
        test_loader_cnn,
        class_names_mnist,
        output_path=os.path.join(cnn_output_dir, "predictions_cnn_mnist.png")
    )

    show_layer_activations(
        best_cnn_mnist,
        test_loader_cnn,
        output_dir=os.path.join(cnn_output_dir, "activations"),
        max_filters=8
    )

    print("\n=== Conclusion CNN MNIST ===")
    print("Le CNN garde la structure spatiale de l'image, contrairement au modèle linéaire et au MLP.")
    print("Les premières couches détectent surtout les contours, les zones actives et les contrastes.")
    print("Les couches suivantes combinent ces informations pour reconnaître progressivement la forme globale du chiffre.")
    print(f"Meilleure configuration CNN MNIST : {best_config_mnist}")
    print(f"Accuracy test CNN MNIST : {test_acc_mnist * 100:.2f}%")

    return {
        "best_model": best_cnn_mnist,
        "best_config": best_config_mnist,
        "results": results_cnn_mnist,
        "test_acc": test_acc_mnist
    }


# ==========================================================
# 13. Main
# ==========================================================

def main():
    """
    Lance toute l'expérience MNIST.
    """

    output_dir = os.path.join(CURRENT_DIR, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    erreurs_path = os.path.join(output_dir, "erreurs_classification.png")
    pca_path = os.path.join(output_dir, "pca_2d.png")

    X_train, X_test, y_train, y_test = prepare_mnist_dataset(max_files=5)

    n_train = min(10000, len(X_train))
    n_test = min(2000, len(X_test))

    X_tr = X_train[:n_train]
    y_tr = y_train[:n_train]
    X_te = X_test[:n_test]
    y_te = y_test[:n_test]

    # ======================================================
    # Modèle linéaire
    # ======================================================

    resultat_lineaire = run_linear_model(X_tr, y_tr, X_te, y_te)

    # ======================================================
    # MLP de base
    # ======================================================

    resultats_mlp_base = run_mlp_models(X_tr, y_tr, X_te, y_te)

    print_comparison_table(resultat_lineaire, resultats_mlp_base)

    # ======================================================
    # Tuning d'architecture MLP
    # ======================================================

    resultats_mlp_tuning, meilleur_nom_tuning, meilleur_modele_tuning = run_mlp_architecture_tuning(
        X_tr,
        y_tr,
        X_te,
        y_te
    )

    print_mlp_architecture_tuning_table(resultats_mlp_tuning)

    # ======================================================
    # Fusion des MLP de base et des MLP du tuning
    # ======================================================

    resultats_mlp = {}
    resultats_mlp.update(resultats_mlp_base)
    resultats_mlp.update(resultats_mlp_tuning)

    meilleur_nom, meilleur_modele = select_best_mlp(resultats_mlp)

    preds_test_best = meilleur_modele["preds_test"]

    # ======================================================
    # Analyse des erreurs du meilleur MLP global
    # ======================================================

    erreurs = collect_classification_errors(X_te, y_te, preds_test_best)

    save_misclassified_images(
        erreurs,
        meilleur_nom,
        erreurs_path
    )

    save_pca_visualization(
        X_te,
        y_te,
        preds_test_best,
        meilleur_nom,
        pca_path
    )

    display_confusion_matrix(
        y_te,
        preds_test_best,
        meilleur_nom
    )

    display_saved_image(erreurs_path, "--- Analyse des erreurs ---")
    display_saved_image(pca_path, "--- Visualisation PCA ---")

    print_final_discussion(
        resultat_lineaire,
        resultats_mlp,
        meilleur_nom
    )

    # ======================================================
    # Rapport visuel MLP : features, activations, heatmaps, radar
    # ======================================================

    generate_mnist_mlp_visual_report(
        X_te=X_te,
        y_te=y_te,
        resultat_lineaire=resultat_lineaire,
        resultats_mlp=resultats_mlp,
        meilleur_nom=meilleur_nom,
        meilleur_modele=meilleur_modele,
        output_dir=output_dir,
        hidden_activation="relu"
    )

    # ======================================================
    # CNN + hyperparameter tuning + visualisation des couches
    # ======================================================

    run_cnn_mnist_experiment(
        X_tr,
        y_tr,
        X_te,
        y_te,
        output_dir
    )


if __name__ == "__main__":
    main()