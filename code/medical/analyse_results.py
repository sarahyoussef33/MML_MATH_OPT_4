import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ==========================================================
# 1. Calcul des métriques binaires
# ==========================================================

def compute_binary_metrics(y_true, y_pred):
    """
    Calcule les métriques utiles pour une classification médicale binaire.

    0 = bénin
    1 = malin
    """

    accuracy = accuracy_score(y_true, y_pred)
    error_rate = 1 - accuracy
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    return {
        "accuracy": accuracy,
        "error_rate": error_rate,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm
    }


# ==========================================================
# 2. Affichage des métriques
# ==========================================================

def print_metrics(model_name, metrics):
    """
    Affiche les métriques principales d'un modèle.
    """

    print(f"\n=== {model_name} ===")
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Erreur    : {metrics['error_rate']:.4f}")
    print(f"Précision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1-score  : {metrics['f1']:.4f}")


# ==========================================================
# 3. Matrice de confusion
# ==========================================================

def plot_confusion_matrix(cm, title, save_path):
    """
    Affiche et sauvegarde éventuellement une matrice de confusion.

    Lecture :
    - haut gauche : vrais bénins
    - haut droite : faux positifs
    - bas gauche : faux négatifs
    - bas droite : vrais malins
    """

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Bénin prédit", "Malin prédit"],
        yticklabels=["Bénin réel", "Malin réel"]
    )

    plt.title(title)
    plt.xlabel("Prédiction")
    plt.ylabel("Vraie classe")
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150)

    plt.show()


# ==========================================================
# 4. Courbe de loss
# ==========================================================

def plot_loss_curve(losses, title="Courbe de loss", save_path=None):
    """
    Trace la loss en fonction des epochs.

    Utilité :
    - vérifier si le modèle apprend ;
    - repérer un éventuel surapprentissage.
    """

    plt.figure(figsize=(7, 5))

    epochs = range(1, len(losses) + 1)

    plt.plot(epochs, losses, marker="o")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150)

    plt.show()


# ==========================================================
# 5. Courbe accuracy
# ==========================================================

def plot_accuracy_curve(accuracies, title="Courbe d'accuracy", save_path=None):
    """
    Trace l'accuracy en fonction des epochs.
    """

    plt.figure(figsize=(7, 5))

    epochs = range(1, len(accuracies) + 1)

    plt.plot(epochs, accuracies, marker="o")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150)

    plt.show()


# ==========================================================
# 6. Courbe comparative train/test
# ==========================================================

def plot_train_test_curves(train_values, test_values, ylabel, title, save_path=None):
    """
    Trace une courbe train/test.

    Exemple :
    - loss train vs loss test
    - accuracy train vs accuracy test
    """

    plt.figure(figsize=(7, 5))

    epochs = range(1, len(train_values) + 1)

    plt.plot(epochs, train_values, marker="o", label="Train")
    plt.plot(epochs, test_values, marker="o", label="Test")

    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150)

    plt.show()


# ==========================================================
# 7. Tableau comparatif final
# ==========================================================

def print_final_comparison(results_dict):
    """
    Affiche un tableau comparatif des modèles.

    results_dict doit être de la forme :
    {
        "Linéaire": metrics_linear,
        "MLP": metrics_mlp,
        "CNN": metrics_cnn
    }
    """

    print("\n" + "=" * 75)
    print("COMPARAISON FINALE - DIAGNOSTIC MÉDICAL")
    print("=" * 75)

    print(f"{'MODÈLE':<20} | {'ACC':>8} | {'ERR':>8} | {'PREC':>8} | {'RECALL':>8} | {'F1':>8}")
    print("-" * 75)

    for model_name, metrics in results_dict.items():
        print(
            f"{model_name:<20} | "
            f"{metrics['accuracy'] * 100:>7.2f}% | "
            f"{metrics['error_rate'] * 100:>7.2f}% | "
            f"{metrics['precision'] * 100:>7.2f}% | "
            f"{metrics['recall'] * 100:>7.2f}% | "
            f"{metrics['f1'] * 100:>7.2f}%"
        )

    print("=" * 75)


# ==========================================================
# 8. Analyse clinique des erreurs
# ==========================================================

def discuss_medical_errors(cm):
    """
    Analyse les erreurs du point de vue médical.
    """

    TN, FP, FN, TP = cm.ravel()

    print("\nAnalyse clinique des erreurs :")
    print(f"Vrais bénins (TN)   : {TN}")
    print(f"Faux positifs (FP)  : {FP}")
    print(f"Faux négatifs (FN)  : {FN}")
    print(f"Vrais malins (TP)   : {TP}")

    print("\nInterprétation :")
    print("- Les faux négatifs sont les erreurs les plus critiques.")
    print("- Un faux négatif signifie qu'un cas malin est prédit comme bénin.")
    print("- Le recall est donc une métrique prioritaire en diagnostic médical.")
    print("- Une accuracy correcte peut masquer un mauvais recall.")