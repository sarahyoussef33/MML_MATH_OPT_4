"""
Entrainement d un CNN simple sur CIFAR-10 avec PyTorch.
"""

import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from cifarFunctions import show_misclassified_images

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from cifar_vector import load_cifar10
except ModuleNotFoundError:
    from cifar.cifar_vector import load_cifar10


class CifarDataset(Dataset):
    """
    Entree : images : tableaux CIFAR-10 ; labels : classes associees.
    Sortie : Dataset PyTorch indexable.
    Description : Adapte les images CIFAR-10 au format attendu par PyTorch.
    """
    def __init__(self, images, labels):
        """
        Entree : Parametres de construction de l objet.
        Sortie : Aucune sortie explicite.
        Description : Initialise les attributs necessaires a l objet.
        """
        # images : (N, 32, 32, 3)
        images = images.astype(np.float32)

        # Normalisation si les pixels sont entre 0 et 255.
        if images.max() > 1:
            images = images / 255.0

        # PyTorch attend les canaux avant la hauteur et la largeur : (N, C, H, W).
        images = np.transpose(images, (0, 3, 1, 2))

        self.images = torch.tensor(images, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        """
        Entree : Aucune entree directe.
        Sortie : Nombre d exemples disponibles.
        Description : Retourne la taille du dataset.
        """
        return len(self.labels)

    def __getitem__(self, index):
        """
        Entree : index : position de l exemple a recuperer.
        Sortie : Image et label correspondant a cet index.
        Description : Permet a PyTorch de lire un exemple du dataset.
        """
        return self.images[index], self.labels[index]


class SimpleCNN(nn.Module):
    """
    Entree : Aucune entree directe.
    Sortie : Modele CNN PyTorch.
    Description : Definit un reseau convolutionnel simple pour classifier CIFAR-10.
    """
    def __init__(self):
        """
        Entree : Parametres de construction de l objet.
        Sortie : Aucune sortie explicite.
        Description : Initialise les attributs necessaires a l objet.
        """
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),   # 32x32x3 -> 32x32x32
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),        # 32x32 -> 16x16

            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # 16x16x32 -> 16x16x64
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),        # 16x16 -> 8x8
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),                                 # 8*8*64 = 4096
            nn.Linear(8 * 8 * 64, 128),
            nn.ReLU(),
            nn.Linear(128, 10)                            # 10 classes CIFAR-10
        )

    def forward(self, x):
        """
        Entree : x : tenseur d entree du modele.
        Sortie : Scores de sortie du modele.
        Description : Applique la propagation avant.
        """
        x = self.features(x)
        x = self.classifier(x)
        return x


def evaluate(model, loader, criterion, device):
    """
    Entree : model : reseau ; loader : donnees ; criterion : loss ; device : CPU ou GPU.
    Sortie : Loss moyenne et accuracy.
    Description : Evalue un modele PyTorch sans mettre a jour ses parametres.
    """
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            _, predicted = torch.max(outputs, dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total

    return avg_loss, accuracy


def train_cifar_cnn():
    """
    Entree : Aucune entree directe.
    Sortie : Modele CNN entraine.
    Description : Charge CIFAR-10, entraine le CNN et affiche ses performances.
    """
    print("Chargement CIFAR-10...")

    X_train, y_train, X_test, y_test = load_cifar10()

    print("X_train :", X_train.shape)
    print("X_test  :", X_test.shape)
    print("y_train :", y_train.shape)
    print("y_test  :", y_test.shape)

    train_dataset = CifarDataset(X_train, y_train)
    test_dataset = CifarDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device utilisé :", device)

    model = SimpleCNN().to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Nombre de paramètres entraînables :", total_params)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    epochs = 5

    print("\n=== Entraînement CNN CIFAR-10 ===")

    for epoch in range(epochs):
        start_time = time.time()

        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            # Forward
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)

            _, predicted = torch.max(outputs, dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / total
        train_accuracy = correct / total

        test_loss, test_accuracy = evaluate(model, test_loader, criterion, device)

        duration = time.time() - start_time

        print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"Train Loss: {train_loss:.4f} - "
            f"Train Accuracy: {train_accuracy:.4f} - "
            f"Test Loss: {test_loss:.4f} - "
            f"Test Accuracy: {test_accuracy:.4f} - "
            f"Temps: {duration:.1f}s"
        )

    print("\n============================================================")
    print("RÉSULTATS CNN CIFAR-10")
    print("============================================================")
    print(f"Accuracy test CNN : {test_accuracy * 100:.2f}%")
    print(f"Erreur test CNN   : {(1 - test_accuracy) * 100:.2f}%")
    print("============================================================")
    class_names = [
    "avion", "voiture", "oiseau", "chat", "cerf",
    "chien", "grenouille", "cheval", "bateau", "camion"
]

    show_misclassified_images(model, test_dataset, device, class_names)

    return model


if __name__ == "__main__":
    train_cifar_cnn()
