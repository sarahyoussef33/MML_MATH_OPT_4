"""
Fonctions CNN communes pour MNIST et CIFAR-10.

Ce fichier contient :
- un modèle CNN flexible ;
- la création de DataLoader PyTorch ;
- les fonctions d'entraînement et d'évaluation ;
- l'hyperparameter tuning ;
- la visualisation des images, prédictions et activations convolutionnelles.
"""

import os
import itertools
import copy

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split

try:
    from commonFunctions.visualsReports import plot_cnn_tuning_heatmap
except ModuleNotFoundError:
    try:
        from visualsReports import plot_cnn_tuning_heatmap
    except ModuleNotFoundError:
        plot_cnn_tuning_heatmap = None


# ==========================================================
# 1. Modèle CNN général
# ==========================================================

class ConvBlock(nn.Module):
    """
    Bloc convolutionnel :
    Conv2d -> ReLU -> Conv2d -> ReLU -> MaxPool -> Dropout

    Ce bloc permet d'ajouter plus de profondeur que le CNN simple.
    """

    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.block(x)


class SimpleCNN(nn.Module):
    """
    CNN flexible.

    Paramètres :
    - in_channels : 1 pour MNIST, 3 pour CIFAR RGB.
    - image_size : 28 pour MNIST, 32 pour CIFAR.
    - channels : tuple indiquant les canaux de chaque bloc convolutionnel.
      Exemple : (32, 64, 128)
    - dropout : taux de dropout.
    """

    def __init__(
        self,
        in_channels,
        image_size,
        num_classes=10,
        channels=(16, 32),
        dropout=0.25
    ):
        super().__init__()

        if image_size // (2 ** len(channels)) < 1:
            raise ValueError(
                f"Architecture trop profonde pour image_size={image_size} "
                f"et channels={channels}."
            )

        layers = []
        current_channels = in_channels

        for out_channels in channels:
            layers.append(ConvBlock(current_channels, out_channels, dropout))
            current_channels = out_channels

        self.features = nn.Sequential(*layers)

        reduced_size = image_size // (2 ** len(channels))
        flatten_size = channels[-1] * reduced_size * reduced_size

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flatten_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ==========================================================
# 2. Création des DataLoader
# ==========================================================

def create_torch_loaders(X_train, y_train, X_test, y_test, image_shape, batch_size=64):
    """
    Crée les DataLoader PyTorch.

    image_shape :
        MNIST : (1, 28, 28)
        CIFAR RGB : (3, 32, 32)
    """

    X_train = np.array(X_train)
    X_test = np.array(X_test)

    X_train = X_train.reshape(-1, *image_shape).astype(np.float32)
    X_test = X_test.reshape(-1, *image_shape).astype(np.float32)

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)

    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)

    full_train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    train_size = int(0.8 * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size

    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


# ==========================================================
# 3. Entraînement / évaluation
# ==========================================================

def train_one_epoch(model, loader, criterion, optimizer, device):
    """
    Entraîne le modèle pendant une epoch.
    """

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == y_batch).sum().item()
        total += y_batch.size(0)

    return total_loss / total, correct / total


def evaluate_cnn(model, loader, criterion, device):
    """
    Évalue le modèle sur un DataLoader.
    """

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)

            total_loss += loss.item() * X_batch.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == y_batch).sum().item()
            total += y_batch.size(0)

    return total_loss / total, correct / total


def build_optimizer(model, config):
    """
    Construit l'optimiseur à partir de la configuration.
    """

    optimizer_name = config.get("optimizer", "adam").lower()

    if optimizer_name == "adam":
        return optim.Adam(
            model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"]
        )

    if optimizer_name == "sgd":
        return optim.SGD(
            model.parameters(),
            lr=config["learning_rate"],
            momentum=0.9,
            weight_decay=config["weight_decay"]
        )

    raise ValueError(f"Optimiseur non reconnu : {optimizer_name}")


def train_cnn_model(model, train_loader, val_loader, config, device):
    """
    Entraîne un CNN et conserve le meilleur état selon la validation accuracy.
    """

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, config)

    best_val_acc = 0
    best_state = None

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }

    for epoch in range(config["epochs"]):
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss, val_acc = evaluate_cnn(
            model,
            val_loader,
            criterion,
            device
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch + 1}/{config['epochs']} | "
            f"train acc = {train_acc:.4f} | val acc = {val_acc:.4f} | "
            f"train loss = {train_loss:.4f} | val loss = {val_loss:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history, best_val_acc


# ==========================================================
# 4. Hyperparameter tuning
# ==========================================================

def get_search_space(dataset_name):
    """
    Définit les hyperparamètres à tester.

    On teste :
    - des puissances de 2 classiques ;
    - des tailles intermédiaires ;
    - des architectures plus profondes ;
    - plusieurs learning rates ;
    - plusieurs dropouts ;
    - plusieurs weight_decay.
    """

    dataset_name = dataset_name.lower()

    if dataset_name == "mnist":
        return {
            "channels": [
                # architectures classiques en puissances de 2
                (16, 32),
                (32, 64),
                (32, 64, 128),

                # architectures non strictement puissances de 2
                (24, 48),
                (48, 96),
                (24, 48, 96),

                # architecture plus développée
                (24, 48, 96, 128)
            ],
            "dropout": [0.1, 0.25],
            "learning_rate": [0.001, 0.0005],
            "weight_decay": [0.0, 1e-4],
            "optimizer": ["adam"],
            "epochs": [5]
        }

    return {
        "channels": [
            # architectures classiques
            (32, 64),
            (32, 64, 128),
            (64, 128, 256),

            # architectures non puissances de 2
            (48, 96),
            (48, 96, 192),

            # architecture plus développée
            (32, 64, 128, 256)
        ],
        "dropout": [0.25, 0.4],
        "learning_rate": [0.001, 0.0005],
        "weight_decay": [1e-4, 5e-4],
        "optimizer": ["adam"],
        "epochs": [8]
    }


def run_cnn_hyperparameter_tuning(
    train_loader,
    val_loader,
    test_loader,
    in_channels,
    image_size,
    dataset_name,
    output_dir
):
    """
    Teste plusieurs architectures et hyperparamètres CNN.

    Retourne :
    - meilleur modèle ;
    - meilleure configuration ;
    - tous les résultats ;
    - accuracy test du meilleur modèle.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    search_space = get_search_space(dataset_name)

    keys = list(search_space.keys())
    values = list(search_space.values())

    best_model = None
    best_config = None
    best_val_acc = 0
    all_results = []

    for combination in itertools.product(*values):
        config = dict(zip(keys, combination))

        print("\n" + "=" * 70)
        print("Test CNN avec config :", config)
        print("=" * 70)

        try:
            model = SimpleCNN(
                in_channels=in_channels,
                image_size=image_size,
                channels=config["channels"],
                dropout=config["dropout"]
            ).to(device)
        except ValueError as error:
            print(f"Configuration ignorée : {error}")
            continue

        model, history, val_acc = train_cnn_model(
            model,
            train_loader,
            val_loader,
            config,
            device
        )

        result = {
            "config": config,
            "val_acc": val_acc,
            "history": history
        }

        all_results.append(result)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_config = config
            best_model = model

    if best_model is None:
        raise ValueError("Aucun modèle CNN valide n'a pu être entraîné.")

    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc = evaluate_cnn(best_model, test_loader, criterion, device)

    print("\n" + "=" * 70)
    print("MEILLEUR CNN")
    print("Config :", best_config)
    print(f"Validation accuracy : {best_val_acc:.4f}")
    print(f"Test accuracy : {test_acc:.4f}")
    print("=" * 70)

    os.makedirs(output_dir, exist_ok=True)

    torch.save(
        best_model.state_dict(),
        os.path.join(output_dir, f"best_cnn_{dataset_name}.pth")
    )

    if plot_cnn_tuning_heatmap is not None:
        plot_cnn_tuning_heatmap(
            results_cnn=all_results,
            output_path=os.path.join(output_dir, f"heatmap_tuning_cnn_{dataset_name}.png")
        )
    else:
        print("Heatmap du tuning CNN non générée : visualsReports.py non importé.")

    return best_model, best_config, all_results, test_acc


# ==========================================================
# 5. Visualisation des images et des activations
# ==========================================================

def show_original_images(loader, class_names, output_path, n_images=8):
    """
    Affiche quelques images du dataset.
    """

    X_batch, y_batch = next(iter(loader))

    n_images = min(n_images, len(X_batch))

    plt.figure(figsize=(14, 4))

    for i in range(n_images):
        img = X_batch[i].detach().cpu()

        if img.shape[0] == 1:
            img_to_show = img.squeeze()
            cmap = "gray"
        else:
            img_to_show = img.permute(1, 2, 0)
            img_to_show = torch.clamp(img_to_show, 0, 1)
            cmap = None

        plt.subplot(1, n_images, i + 1)
        plt.imshow(img_to_show, cmap=cmap)
        plt.title(class_names[y_batch[i].item()])
        plt.axis("off")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.show()


def get_activations(model, image):
    """
    Récupère les activations des couches Conv2d.
    """

    activations = {}

    def hook_fn(name):
        def hook(module, input, output):
            activations[name] = output.detach().cpu()
        return hook

    hooks = []

    conv_counter = 0

    for name, layer in model.features.named_modules():
        if isinstance(layer, nn.Conv2d):
            layer_name = f"conv_{conv_counter}"
            hooks.append(layer.register_forward_hook(hook_fn(layer_name)))
            conv_counter += 1

    model.eval()

    with torch.no_grad():
        _ = model(image)

    for hook in hooks:
        hook.remove()

    return activations


def show_layer_activations(model, loader, output_dir, max_filters=8):
    """
    Affiche ce que chaque couche convolutionnelle lit.
    """

    os.makedirs(output_dir, exist_ok=True)

    device = next(model.parameters()).device

    X_batch, y_batch = next(iter(loader))
    image = X_batch[0:1].to(device)

    activations = get_activations(model, image)

    for layer_name, activation in activations.items():
        activation = activation[0]

        nb_filters = min(max_filters, activation.shape[0])

        plt.figure(figsize=(2.4 * nb_filters, 3))

        for i in range(nb_filters):
            plt.subplot(1, nb_filters, i + 1)
            plt.imshow(activation[i], cmap="viridis")
            plt.title(f"Filtre {i}")
            plt.axis("off")

        plt.suptitle(f"Ce que lit la couche {layer_name}")
        plt.tight_layout()

        save_path = os.path.join(output_dir, f"{layer_name}.png")
        plt.savefig(save_path, dpi=120)
        plt.show()


def show_cnn_predictions(model, loader, class_names, output_path, n_images=8):
    """
    Affiche quelques prédictions du CNN.
    """

    device = next(model.parameters()).device

    X_batch, y_batch = next(iter(loader))
    X_batch = X_batch.to(device)

    model.eval()

    with torch.no_grad():
        outputs = model(X_batch)
        predictions = outputs.argmax(dim=1).cpu()

    X_batch = X_batch.cpu()

    n_images = min(n_images, len(X_batch))

    plt.figure(figsize=(14, 4))

    for i in range(n_images):
        img = X_batch[i]

        if img.shape[0] == 1:
            img_to_show = img.squeeze()
            cmap = "gray"
        else:
            img_to_show = img.permute(1, 2, 0)
            img_to_show = torch.clamp(img_to_show, 0, 1)
            cmap = None

        true_label = class_names[y_batch[i].item()]
        pred_label = class_names[predictions[i].item()]

        plt.subplot(1, n_images, i + 1)
        plt.imshow(img_to_show, cmap=cmap)
        plt.title(f"Vrai: {true_label}\nPrédit: {pred_label}", fontsize=9)
        plt.axis("off")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.show()