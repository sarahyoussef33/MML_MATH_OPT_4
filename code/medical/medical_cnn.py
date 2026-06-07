import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


class MedicalCNN(nn.Module):
    """
    Réseau convolutionnel adapté aux images médicales en niveaux de gris.

    Entrée NumPy avant conversion :
    - X de forme (N, 128, 128, 1)

    Entrée PyTorch après conversion :
    - X de forme (N, 1, 128, 128)

    Sortie :
    - 2 scores :
        classe 0 = bénin
        classe 1 = malin
    """

    def __init__(self, input_size=128):
        super(MedicalCNN, self).__init__()

        self.features = nn.Sequential(
            # Entrée : 1 x 128 x 128
            nn.Conv2d(
                in_channels=1,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Sortie : 32 x 64 x 64

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Sortie : 64 x 32 x 32

            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            
            
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
            # Sortie : 128 x 16 x 16 si input_size = 128
        )

        final_spatial_size = input_size // 8
        flattened_size = 128 * final_spatial_size * final_spatial_size

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        """
        Propagation avant du CNN.
        """

        x = self.features(x)
        x = self.classifier(x)
        return x


def convert_numpy_images_to_torch(X):
    """
    Convertit les images NumPy en tenseurs PyTorch.

    Format NumPy :
    (N, H, W, C)

    Format PyTorch :
    (N, C, H, W)
    """

    X_tensor = torch.tensor(X, dtype=torch.float32)

    if X_tensor.ndim != 4:
        raise ValueError(
            f"X doit avoir 4 dimensions (N, H, W, C), mais a la forme {X_tensor.shape}"
        )

    return X_tensor.permute(0, 3, 1, 2)


def convert_labels_to_torch(y):
    """
    Convertit les labels NumPy en tenseurs PyTorch.

    Les labels doivent être des entiers :
    - 0 pour bénin
    - 1 pour malin
    """

    return torch.tensor(y, dtype=torch.long)


def create_medical_dataloader(X, y, batch_size=32, shuffle=False):
    """
    Crée un DataLoader PyTorch à partir des images et des labels.
    """

    X_tensor = convert_numpy_images_to_torch(X)
    y_tensor = convert_labels_to_torch(y)

    dataset = TensorDataset(X_tensor, y_tensor)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0
    )

    return loader


def evaluate_medical_cnn(model, data_loader):
    """
    Évalue le CNN sur un DataLoader.

    Retourne :
    - accuracy
    - prédictions
    """

    model.eval()

    predictions = []
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in data_loader:
            outputs = model(images)

            _, predicted = torch.max(outputs, dim=1)

            predictions.extend(predicted.cpu().numpy())

            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total if total > 0 else 0

    return accuracy, predictions


def train_medical_cnn(
    X_train,
    y_train,
    X_test,
    y_test,
    epochs=5,
    batch_size=32,
    learning_rate=0.001
):
    """
    Entraîne le CNN médical.

    Étapes :
    1. convertir les tableaux NumPy en tenseurs PyTorch ;
    2. créer les DataLoader ;
    3. faire la propagation avant ;
    4. calculer la loss ;
    5. faire la rétropropagation automatique avec loss.backward() ;
    6. mettre à jour les paramètres avec Adam ;
    7. évaluer le modèle sur le test.
    """

    input_size = X_train.shape[1]

    train_loader = create_medical_dataloader(
        X_train,
        y_train,
        batch_size=batch_size,
        shuffle=True
    )

    test_loader = create_medical_dataloader(
        X_test,
        y_test,
        batch_size=batch_size,
        shuffle=False
    )

    model = MedicalCNN(input_size=input_size)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    for epoch in range(epochs):
        model.train()

        total_loss = 0.0
        correct_train = 0
        total_train = 0

        for images, labels in train_loader:
            outputs = model(images)

            loss = criterion(outputs, labels)

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

            _, predicted = torch.max(outputs, dim=1)

            correct_train += (predicted == labels).sum().item()
            total_train += labels.size(0)

        loss_moyenne = total_loss / len(train_loader)
        accuracy_train = correct_train / total_train if total_train > 0 else 0

        accuracy_test, _ = evaluate_medical_cnn(model, test_loader)

        print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"Loss: {loss_moyenne:.4f} - "
            f"Train Acc: {accuracy_train:.4f} - "
            f"Test Acc: {accuracy_test:.4f}"
        )

    final_test_accuracy, predictions = evaluate_medical_cnn(
        model,
        test_loader
    )

    return model, predictions


# ==========================================================
# CNN dual-view (CC + MLO)
# ==========================================================

class ViewEncoder(nn.Module):
    """Encodeur convolutionnel pour une seule vue. Entrée : (N, 1, H, W)."""

    def __init__(self, input_size=128, embed_dim=256):
        super(ViewEncoder, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        flat_dim = 128 * (input_size // 8) ** 2
        self.projection = nn.Sequential(nn.Flatten(), nn.Linear(flat_dim, embed_dim), nn.ReLU(), nn.Dropout(0.3))

    def forward(self, x):
        return self.projection(self.features(x))


class DualViewCNN(nn.Module):
    """
    CNN deux branches : une par vue (CC et MLO).
    Les embeddings sont concaténés puis classifiés.

    Entrées : x_cc (N,1,H,W), x_mlo (N,1,H,W)
    Sortie  : logits (N, 2)
    """

    def __init__(self, input_size=128, embed_dim=256):
        super(DualViewCNN, self).__init__()
        self.encoder_cc  = ViewEncoder(input_size, embed_dim)
        self.encoder_mlo = ViewEncoder(input_size, embed_dim)
        self.classifier  = nn.Sequential(
            nn.Linear(embed_dim * 2, 256), nn.ReLU(), nn.Dropout(0.4), nn.Linear(256, 2)
        )

    def forward(self, x_cc, x_mlo):
        return self.classifier(torch.cat([self.encoder_cc(x_cc), self.encoder_mlo(x_mlo)], dim=1))


def train_dual_view_cnn(
    X_cc_train, X_mlo_train, y_train,
    X_cc_test,  X_mlo_test,  y_test,
    epochs=10, batch_size=16, learning_rate=0.0005
):
    """Entraîne le DualViewCNN sur des paires (CC, MLO)."""

    input_size = X_cc_train.shape[1]

    def make_loader(X_cc, X_mlo, y, shuffle):
        from torch.utils.data import TensorDataset, DataLoader
        ds = TensorDataset(
            convert_numpy_images_to_torch(X_cc),
            convert_numpy_images_to_torch(X_mlo),
            convert_labels_to_torch(y)
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)

    train_loader = make_loader(X_cc_train, X_mlo_train, y_train, shuffle=True)
    test_loader  = make_loader(X_cc_test,  X_mlo_test,  y_test,  shuffle=False)

    model     = DualViewCNN(input_size=input_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    losses           = []
    train_accuracies = []
    test_accuracies  = []

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for cc, mlo, labels in train_loader:
            outputs = model(cc, mlo)
            loss    = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            _, predicted = torch.max(outputs, dim=1)
            correct += (predicted == labels).sum().item()
            total   += labels.size(0)

        # Évaluation test
        model.eval()
        correct_test, total_test, predictions = 0, 0, []
        with torch.no_grad():
            for cc, mlo, labels in test_loader:
                outputs = model(cc, mlo)
                _, predicted = torch.max(outputs, dim=1)
                predictions.extend(predicted.cpu().numpy())
                correct_test += (predicted == labels).sum().item()
                total_test   += labels.size(0)

        loss_moy  = total_loss / len(train_loader)
        acc_train = correct / total if total > 0 else 0
        acc_test  = correct_test / total_test if total_test > 0 else 0

        losses.append(loss_moy)
        train_accuracies.append(acc_train)
        test_accuracies.append(acc_test)

        print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"Loss: {loss_moy:.4f} - "
            f"Train Acc: {acc_train:.4f} - "
            f"Test Acc: {acc_test:.4f}"
        )

    return model, predictions, losses, train_accuracies, test_accuracies