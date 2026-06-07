"""
Demonstration des operations de convolution sur CIFAR-10.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np



sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cifar.convolution import (
    convolution_2d,
    convolution_3d,
    max_pooling_2d,
    flatten_volume,
    get_classic_filters,
    display_original_and_filtered,
    display_multiple_filters
)
try:
    from cifar_vector import load_cifar10
except ModuleNotFoundError:
    from cifar.cifar_vector import load_cifar10
try:
    from cifarFunctions import normalize_images, prepare_gray_images
except ModuleNotFoundError:
    from cifar.cifarFunctions import normalize_images, prepare_gray_images


def run_cifar_convolution_demo():
    """
    Entree : Aucune entree directe.
    Sortie : Aucune sortie retournee.
    Description : Execute les demonstrations de convolution, filtres, pooling et flatten sur CIFAR-10.
    """
    X_train_c, y_train_c, X_test_c, y_test_c = load_cifar10()
    X_test_c = normalize_images(X_test_c)
    X_test_gray = prepare_gray_images(X_test_c)

    # ==========================================================
    # 2.3.1 Convolution sur image en niveaux de gris
    # ==========================================================

    image_gray = X_test_gray[0].reshape(32, 32)

    K = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])

    M_prime = convolution_2d(image_gray, K)

    display_original_and_filtered(
        image_gray,
        M_prime,
        "Image filtree"
    )

    # ==========================================================
    # 2.3.2 Tester plusieurs filtres
    # ==========================================================

    filters, names = get_classic_filters()
    display_multiple_filters(image_gray, filters, names)

    # ==========================================================
    # 2.3.3 Convolution sur image couleur
    # ==========================================================

    image_rgb = X_test_c[0]

    K_rgb = np.random.randn(3, 3, 3) * 0.1

    feature_map_rgb = convolution_3d(image_rgb, K_rgb)

    plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(image_rgb)
    plt.title("Image originale RGB")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(feature_map_rgb, cmap="gray")
    plt.title("Carte de caracteristiques")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    # ==========================================================
    # 2.4.1 Max-pooling
    # ==========================================================

    pooled = max_pooling_2d(feature_map_rgb)

    plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(feature_map_rgb, cmap="gray")
    plt.title("Avant pooling")

    plt.subplot(1, 2, 2)
    plt.imshow(pooled, cmap="gray")
    plt.title("Apres pooling")

    plt.tight_layout()
    plt.show()

    # ==========================================================
    # 2.4.3 Flatten
    # ==========================================================

    volume = np.random.randn(8, 8, 64)
    flatten = flatten_volume(volume)

    print("Shape volume :", volume.shape)
    print("Shape apres flatten :", flatten.shape)


if __name__ == "__main__":
    run_cifar_convolution_demo()
