"""
Fonctions de convolution, pooling et affichage des filtres.
"""

import numpy as np
import matplotlib.pyplot as plt


def zero_padding_2d(image, padding=1):
    """
    Entree : image : matrice 2D ; padding : taille du bord ajoute.
    Sortie : Image 2D agrandie avec des zeros autour.
    Description : Ajoute un contour de zeros a une image en niveaux de gris.
    """
    h, w = image.shape
    padded = np.zeros((h + 2 * padding, w + 2 * padding))
    padded[padding:padding+h, padding:padding+w] = image
    return padded


def zero_padding_3d(volume, padding=1):
    """
    Entree : volume : image 3D ; padding : taille du bord ajoute.
    Sortie : Volume agrandi avec des zeros autour.
    Description : Ajoute un contour de zeros a une image multi-canaux.
    """
    h, w, c = volume.shape
    padded = np.zeros((h + 2 * padding, w + 2 * padding, c))
    padded[padding:padding+h, padding:padding+w, :] = volume
    return padded


def convolution_2d(image, kernel, bias=0):
    """
    Entree : image : matrice 2D ; kernel : filtre 3x3 ; bias : biais optionnel.
    Sortie : Carte filtree de meme hauteur et largeur.
    Description : Applique une convolution 2D avec padding pour conserver la taille.
    """
    h, w = image.shape
    padded = zero_padding_2d(image, padding=1)
    output = np.zeros((h, w))

    for u in range(h):
        for v in range(w):
            # Bloc local 3x3 centre sur le pixel courant grace au padding.
            bloc = padded[u:u+3, v:v+3]
            output[u, v] = np.sum(bloc * kernel) + bias

    return output


def convolution_3d(volume, kernel, bias=0):
    """
    Entree : volume : image multi-canaux ; kernel : filtre 3x3xC ; bias : biais optionnel.
    Sortie : Carte de caracteristiques 2D.
    Description : Applique une convolution sur toutes les couches du volume.
    """
    h, w, c = volume.shape
    padded = zero_padding_3d(volume, padding=1)
    output = np.zeros((h, w))

    for u in range(h):
        for v in range(w):
            # Le filtre parcourt la hauteur, la largeur et tous les canaux.
            bloc = padded[u:u+3, v:v+3, :]
            output[u, v] = np.sum(bloc * kernel) + bias

    return output


def apply_multiple_filters(volume, filters, biases=None):
    """
    Entree : volume : image multi-canaux ; filters : liste de filtres ; biases : biais optionnels.
    Sortie : Volume de cartes de caracteristiques.
    Description : Applique plusieurs filtres et empile leurs sorties.
    """
    if biases is None:
        biases = [0] * len(filters)

    feature_maps = []

    for K, b in zip(filters, biases):
        feature_map = convolution_3d(volume, K, b)
        feature_maps.append(feature_map)

    return np.stack(feature_maps, axis=2)


def max_pooling_2d(feature_map, pool_size=2, stride=2):
    """
    Entree : feature_map : carte 2D ; pool_size : taille fenetre ; stride : pas.
    Sortie : Carte reduite apres max-pooling.
    Description : Garde la valeur maximale dans chaque fenetre de pooling.
    """
    h, w = feature_map.shape
    out_h = h // stride
    out_w = w // stride

    pooled = np.zeros((out_h, out_w))

    for i in range(out_h):
        for j in range(out_w):
            # Chaque fenetre de pooling est reduite a sa valeur maximale.
            bloc = feature_map[
                i*stride:i*stride+pool_size,
                j*stride:j*stride+pool_size
            ]
            pooled[i, j] = np.max(bloc)

    return pooled


def flatten_volume(volume):
    """
    Entree : volume : tableau 3D.
    Sortie : Vecteur colonne.
    Description : Transforme un volume en vecteur colonne.
    """
    return volume.reshape(-1, 1)


def get_classic_filters():
    """
    Entree : Aucune entree directe.
    Sortie : Liste de filtres et leurs noms.
    Description : Construit plusieurs filtres classiques de traitement d image.
    """
    K1 = np.array([[1, 1, 1],
                   [1, 1, 1],
                   [1, 1, 1]]) / 9

    K2 = np.array([[0, -1, 0],
                   [-1, 5, -1],
                   [0, -1, 0]])

    K3 = np.array([[-1, -1, -1],
                   [-1, 8, -1],
                   [-1, -1, -1]])

    K4 = np.array([[-1, 0, 1],
                   [-1, 0, 1],
                   [-1, 0, 1]])

    K5 = np.array([[-1, -1, -1],
                   [0, 0, 0],
                   [1, 1, 1]])

    K6 = np.array([[0, 1, 1],
                   [-1, 0, 1],
                   [-1, -1, 0]])

    filters = [K1, K2, K3, K4, K5, K6]
    names = ["Lissage", "Accentuation", "Contours", "Vertical", "Horizontal", "Diagonal"]

    return filters, names


def display_original_and_filtered(image, filtered_image, title_filtered):
    """
    Entree : image : image source ; filtered_image : image filtree ; title_filtered : titre.
    Sortie : Aucune sortie retournee.
    Description : Affiche cote a cote une image originale et sa version filtree.
    """
    plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(image, cmap="gray")
    plt.title("Image originale")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(filtered_image, cmap="gray")
    plt.title(title_filtered)
    plt.axis("off")

    plt.tight_layout()
    plt.show()


def display_multiple_filters(image, filters, names):
    """
    Entree : image : image source ; filters : filtres ; names : noms des filtres.
    Sortie : Aucune sortie retournee.
    Description : Affiche le resultat de plusieurs filtres sur la meme image.
    """
    plt.figure(figsize=(12, 8))

    for i, K in enumerate(filters):
        filtered = convolution_2d(image, K)

        plt.subplot(2, 3, i + 1)
        plt.imshow(filtered, cmap="gray")
        plt.title(names[i])
        plt.axis("off")

    plt.suptitle("Effet des différents filtres")
    plt.tight_layout()
    plt.show()
