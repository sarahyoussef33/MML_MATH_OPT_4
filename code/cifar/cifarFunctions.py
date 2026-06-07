"""
Fonctions de pretraitement communes aux experiences CIFAR-10.
"""

import numpy as np
import matplotlib.pyplot as plt
import torch

def rgb_to_gray(X):
    """
    Entree : X : images RGB de forme (N, H, W, 3).
    Sortie : Tableau 2D par image contenant les niveaux de gris.
    Description : Convertit chaque pixel RGB en intensite de gris avec la ponderation standard des canaux.
    """
    return 0.299 * X[:, :, :, 0] + 0.587 * X[:, :, :, 1] + 0.114 * X[:, :, :, 2]


def flatten_images(X):
    """
    Entree : X : lot d images avec dimensions spatiales.
    Sortie : Tableau de forme (N, nombre_de_pixels).
    Description : Aplatit chaque image en vecteur pour les modeles lineaires ou MLP.
    """
    return X.reshape(len(X), -1)


def normalize_images(X):
    """
    Entree : X : images ou pixels sous forme de tableau NumPy.
    Sortie : Tableau en float64 avec valeurs ramenees entre 0 et 1.
    Description : Normalise les intensites en divisant par 255.
    """
    return X.astype(np.float64) / 255.0


def prepare_gray_images(X):
    """
    Entree : X : images RGB normalisees ou brutes.
    Sortie : Images en niveaux de gris aplaties.
    Description : Convertit les images en gris puis les transforme en vecteurs.
    """
    X_gray = rgb_to_gray(X)
    return flatten_images(X_gray)


def prepare_rgb_images(X):
    """
    Entree : X : images RGB.
    Sortie : Images RGB aplaties.
    Description : Transforme les trois canaux couleur en un seul vecteur par image.
    """
    return flatten_images(X)


def compute_error_rate(y_true, y_pred):
    """
    Entree : y_true : vraies classes ; y_pred : classes predites.
    Sortie : Taux d erreur de classification.
    Description : Calcule la proportion de predictions incorrectes.
    """
    return 1 - np.mean(y_pred == y_true)


def show_misclassified_images(model, dataset, device, class_names, max_images=9):
    model.eval()
    shown = 0

    plt.figure(figsize=(10, 10))

    with torch.no_grad():
        for image, label in dataset:
            input_image = image.unsqueeze(0).to(device)

            outputs = model(input_image)
            predicted = torch.argmax(outputs, dim=1).item()

            true_label = label.item()

            if predicted != true_label:
                shown += 1

                # image est au format PyTorch : C × H × W
                # pour l'afficher avec matplotlib, on repasse en H × W × C
                img_display = image.permute(1, 2, 0).numpy()

                plt.subplot(3, 3, shown)
                plt.imshow(img_display)
                plt.title(
                    f"Vrai: {class_names[true_label]}\nPrédit: {class_names[predicted]}"
                )
                plt.axis("off")

                if shown >= max_images:
                    break

    plt.tight_layout()
    plt.show()