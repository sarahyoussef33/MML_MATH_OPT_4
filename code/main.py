"""
Menu principal du projet.

Ce fichier permet de choisir une base de données, puis le modèle à appliquer :

- MNIST :
    1. modèle linéaire ;
    2. MLP ;
    3. expérience complète avec linéaire + MLP + CNN + tuning + visualisation des couches.

- CIFAR-10 :
    1. modèle linéaire sur données vectorisées ;
    2. MLP sur données vectorisées ;
    3. ancien CNN simple ;
    4. démo convolution / pooling ;
    5. pipeline complet avec linéaire + MLP + CNN + tuning + visualisation des couches.

- Medical :
    1. modèle linéaire ;
    2. MLP ;
    3. CNN ;
    4. pipeline complet.
"""

import os
import sys
import importlib


# ==========================================================
# 0. Configuration générale des chemins
# ==========================================================

CURRENT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))

PATHS_TO_ADD = [
    CURRENT_DIR,
    os.path.join(CURRENT_DIR, "mnist"),
    os.path.join(CURRENT_DIR, "cifar"),
    os.path.join(CURRENT_DIR, "medical"),
    os.path.join(CURRENT_DIR, "commonFunctions"),
]

for path in PATHS_TO_ADD:
    if path not in sys.path:
        sys.path.append(path)


# ==========================================================
# 1. Fonctions utilitaires du menu
# ==========================================================

def load_project_module(module_name, folder_name):
    """
    Entrée :
        module_name : nom du module Python à charger.
        folder_name : dossier du module dans code/.

    Sortie :
        Module Python importé.

    Description :
        Charge un module du projet sans utiliser d'import direct.
        Cela évite certains problèmes de chemins avec les imports locaux.
    """

    module_dir = os.path.join(CURRENT_DIR, folder_name)

    if module_dir not in sys.path:
        sys.path.append(module_dir)

    return importlib.import_module(module_name)


def print_menu(title, options):
    """
    Entrée :
        title : titre du menu.
        options : dictionnaire {choix: libellé}.

    Sortie :
        Aucune sortie retournée.

    Description :
        Affiche un menu numéroté dans le terminal.
    """

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    for key, label in options.items():
        print(f"{key}. {label}")


def ask_choice(title, options):
    """
    Entrée :
        title : titre du menu.
        options : dictionnaire {choix: libellé}.

    Sortie :
        Choix valide saisi par l'utilisateur.

    Description :
        Redemande une saisie tant que le choix n'est pas valide.
    """

    while True:
        print_menu(title, options)
        choice = input("Votre choix : ").strip()

        if choice in options:
            return choice

        print("Choix invalide. Veuillez recommencer.")


def safe_run(function_to_run, error_context):
    """
    Entrée :
        function_to_run : fonction à exécuter.
        error_context : message décrivant l'expérience lancée.

    Sortie :
        Aucune sortie retournée.

    Description :
        Lance une fonction et affiche une erreur lisible si un problème apparaît.
        Cela évite que l'utilisateur se perde dans un long traceback.
    """

    try:
        function_to_run()
    except ModuleNotFoundError as error:
        print("\nErreur d'import.")
        print(f"Contexte : {error_context}")
        print(f"Détail : {error}")
        print("Vérifie que le fichier existe bien dans le bon dossier et que son nom est exact.")
    except FileNotFoundError as error:
        print("\nFichier introuvable.")
        print(f"Contexte : {error_context}")
        print(f"Détail : {error}")
        print("Vérifie le chemin des données ou des fichiers du projet.")
    except Exception as error:
        print("\nUne erreur est survenue pendant l'exécution.")
        print(f"Contexte : {error_context}")
        print(f"Détail : {type(error).__name__}: {error}")


# ==========================================================
# 2. Menu MNIST
# ==========================================================

def prepare_mnist_subset():
    """
    Entrée :
        Aucune entrée directe.

    Sortie :
        X_tr, y_tr, X_te, y_te.

    Description :
        Charge MNIST avec les fonctions existantes et limite les tailles utilisées.
    """

    mnist_module = load_project_module("mnist", "mnist")

    X_train, X_test, y_train, y_test = mnist_module.prepare_mnist_dataset(max_files=5)

    n_train = min(10000, len(X_train))
    n_test = min(2000, len(X_test))

    return (
        X_train[:n_train],
        y_train[:n_train],
        X_test[:n_test],
        y_test[:n_test],
    )


def run_mnist_menu():
    """
    Entrée :
        Aucune entrée directe.

    Sortie :
        Aucune sortie retournée.

    Description :
        Lance le menu des modèles disponibles pour MNIST.
    """

    mnist_module = load_project_module("mnist", "mnist")

    options = {
        "1": "Modèle linéaire MNIST",
        "2": "MLP MNIST",
        "3": "Expérience complète MNIST : linéaire + MLP + CNN + tuning + visualisation",
        "0": "Retour",
    }

    choice = ask_choice("MNIST - choix de l'expérience", options)

    if choice == "0":
        return

    if choice == "3":
        mnist_module.main()
        return

    X_tr, y_tr, X_te, y_te = prepare_mnist_subset()

    if choice == "1":
        result_linear = mnist_module.run_linear_model(
            X_tr,
            y_tr,
            X_te,
            y_te
        )

        print(
            "\nErreur test modèle linéaire MNIST : "
            f"{result_linear['err_test'] * 100:.2f}%"
        )
        return

    result_mlp = mnist_module.run_mlp_models(
        X_tr,
        y_tr,
        X_te,
        y_te
    )

    best_name, _ = mnist_module.select_best_mlp(result_mlp)

    print("\n" + "=" * 55)
    print(f"{'MODÈLE':<25} | {'ERR TRAIN':>10} | {'ERR TEST':>9}")
    print("-" * 55)

    for model_name, result in result_mlp.items():
        print(
            f"{model_name:<25} | "
            f"{result['err_train'] * 100:>9.2f}% | "
            f"{result['err_test'] * 100:>8.2f}%"
        )

    print("=" * 55)
    print(f"\nMeilleur MLP MNIST : {best_name}")


# ==========================================================
# 3. Menu CIFAR-10
# ==========================================================

def ask_cifar_representation():
    """
    Entrée :
        Aucune entrée directe.

    Sortie :
        Représentation choisie : gray ou rgb.

    Description :
        Demande si CIFAR-10 doit être utilisé en niveaux de gris ou en RGB.
    """

    options = {
        "1": "Niveaux de gris",
        "2": "RGB",
    }

    choice = ask_choice("CIFAR-10 - représentation des images", options)

    if choice == "1":
        return "gray"

    return "rgb"


def prepare_cifar_vectors(representation):
    """
    Entrée :
        representation : gray ou rgb.

    Sortie :
        X_tr, y_tr, X_te, y_te.

    Description :
        Charge CIFAR-10, normalise les images et les vectorise.
    """

    cifar_vector = load_project_module("cifar_vector", "cifar")
    cifar_functions = load_project_module("cifarFunctions", "cifar")

    X_train, y_train, X_test, y_test = cifar_vector.load_cifar10()

    X_train = cifar_functions.normalize_images(X_train)
    X_test = cifar_functions.normalize_images(X_test)

    if representation == "gray":
        X_train = cifar_functions.prepare_gray_images(X_train)
        X_test = cifar_functions.prepare_gray_images(X_test)
    else:
        X_train = cifar_functions.prepare_rgb_images(X_train)
        X_test = cifar_functions.prepare_rgb_images(X_test)

    n_train = min(10000, len(X_train))
    n_test = min(2000, len(X_test))

    return (
        X_train[:n_train],
        y_train[:n_train],
        X_test[:n_test],
        y_test[:n_test],
    )


def run_cifar_menu():
    """
    Entrée :
        Aucune entrée directe.

    Sortie :
        Aucune sortie retournée.

    Description :
        Lance le menu des modèles et démonstrations disponibles pour CIFAR-10.
    """

    cifar_vector = load_project_module("cifar_vector", "cifar")
    cifar_cnn = load_project_module("cifar_cnn", "cifar")
    cifar_cnn_train = load_project_module("cifar_cnn_train", "cifar")

    options = {
        "1": "Modèle linéaire CIFAR-10 vectorisé",
        "2": "MLP CIFAR-10 vectorisé",
        "3": "Ancien CNN simple CIFAR-10",
        "4": "Démo convolution / pooling",
        "5": "Pipeline complet CIFAR-10 : gris/RGB + CNN + tuning + visualisation",
        "0": "Retour",
    }

    choice = ask_choice("CIFAR-10 - choix de l'expérience", options)

    if choice == "0":
        return

    if choice == "3":
        cifar_cnn_train.train_cifar_cnn()
        return

    if choice == "4":
        cifar_cnn.run_cifar_convolution_demo()
        return

    if choice == "5":
        cifar_vector.run_cifar_vector_pipeline()
        return

    representation = ask_cifar_representation()
    X_tr, y_tr, X_te, y_te = prepare_cifar_vectors(representation)

    if choice == "1":
        result = cifar_vector.train_and_evaluate_linear(
            X_tr,
            y_tr,
            X_te,
            y_te,
            epochs=5,
            learning_rate=0.01,
        )

        cifar_vector.print_results_table(
            "Résultat CIFAR-10 - modèle linéaire",
            {"Linéaire": result}
        )
        return

    result = cifar_vector.train_and_evaluate_mlp(
        X_tr,
        y_tr,
        X_te,
        y_te,
        hidden_layers_sizes=[128, 64],
        epochs=5,
        learning_rate=0.01,
    )

    cifar_vector.print_results_table(
        "Résultat CIFAR-10 - MLP",
        {"MLP [128, 64]": result}
    )


# ==========================================================
# 4. Menu Medical
# ==========================================================

def prepare_medical_data():
    """
    Entrée :
        Aucune entrée directe.

    Sortie :
        X_train, X_test, y_train, y_test, X_train_flat, X_test_flat.

    Description :
        Charge et prépare les données médicales pour les modèles disponibles.
    """

    medical_functions = load_project_module("medicalFunctions", "medical")

    data_dir = os.path.join(PROJECT_ROOT, "data")
    csv_path = os.path.join(data_dir, "csv", "mass_case_description_train_set.csv")

    df_metadata = medical_functions.load_medical_metadata(csv_path)

    X, y = medical_functions.build_medical_dataset(
        df_metadata,
        image_root=data_dir,
        target_size=(128, 128),
        max_images=None,
    )

    X_train, X_test, y_train, y_test = medical_functions.split_medical_dataset(
        X,
        y
    )

    X_train_flat = medical_functions.flatten_medical_images(X_train)
    X_test_flat = medical_functions.flatten_medical_images(X_test)

    return X_train, X_test, y_train, y_test, X_train_flat, X_test_flat


def run_medical_menu():
    """
    Entrée :
        Aucune entrée directe.

    Sortie :
        Aucune sortie retournée.

    Description :
        Lance le menu des modèles disponibles pour les données médicales.
    """

    medical_main = load_project_module("medical_main", "medical")
    analyse_results = load_project_module("analyse_results", "medical")

    options = {
        "1": "Modèle linéaire médical",
        "2": "MLP médical",
        "3": "CNN médical",
        "4": "Pipeline médical complet : linéaire + MLP + CNN",
        "0": "Retour",
    }

    choice = ask_choice("Medical - choix de l'expérience", options)

    if choice == "0":
        return

    if choice == "4":
        medical_main.run_medical_pipeline()
        return

    X_train, X_test, y_train, y_test, X_train_flat, X_test_flat = prepare_medical_data()

    if choice == "1":
        metrics = medical_main.run_linear_medical_model(
            X_train_flat,
            y_train,
            X_test_flat,
            y_test,
        )

        analyse_results.print_metrics(
            "Modèle linéaire médical",
            metrics
        )
        return

    if choice == "2":
        metrics = medical_main.run_mlp_medical_model(
            X_train_flat,
            y_train,
            X_test_flat,
            y_test,
        )

        analyse_results.print_metrics(
            "MLP médical",
            metrics
        )
        return

    _, metrics = medical_main.run_cnn_medical_model(
        X_train,
        y_train,
        X_test,
        y_test
    )

    analyse_results.print_metrics(
        "CNN médical",
        metrics
    )


# ==========================================================
# 5. Menu principal
# ==========================================================

def main():
    """
    Entrée :
        Aucune entrée directe.

    Sortie :
        Aucune sortie retournée.

    Description :
        Point d'entrée du menu principal du projet.
    """

    options = {
        "1": "MNIST",
        "2": "CIFAR-10",
        "3": "Medical",
        "0": "Quitter",
    }

    actions = {
        "1": lambda: safe_run(run_mnist_menu, "Menu MNIST"),
        "2": lambda: safe_run(run_cifar_menu, "Menu CIFAR-10"),
        "3": lambda: safe_run(run_medical_menu, "Menu Medical"),
    }

    while True:
        choice = ask_choice(
            "Menu principal - choix de la base de données",
            options
        )

        if choice == "0":
            print("Fin du programme.")
            break

        actions[choice]()


if __name__ == "__main__":
    main()