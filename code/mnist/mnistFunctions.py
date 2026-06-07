
"""
Fonctions specifiques au chargement et au pretraitement de MNIST.
"""

import os
import numpy as np
from PIL import Image


# Charger MNIST
def charger_mnist(folder_path, coords, max_files=5):
    """
    Entree : folder_path : dossier images ; coords : zone de crop ; max_files : fichiers par classe.
    Sortie : X normalise et y labels.
    Description : Charge les planches MNIST, decoupe les chiffres, les redimensionne et les vectorise.
    """
    X_list, y_list = [], []
    all_files = os.listdir(folder_path)
    NB_LIGNES, NB_COLONNES = 25, 40

    for nb in range(10):
        target_files = [f for f in all_files if f"MNIST-{nb}_" in f and f.endswith('.png')][:max_files]

        # Récupérer les images et les labels
        for filename in target_files:
            img = Image.open(os.path.join(folder_path, filename)).convert('L')
            img_array = np.array(img.crop(coords))
            height, width = img_array.shape
            r_step, c_step = height / NB_LIGNES, width / NB_COLONNES

            for r in range(NB_LIGNES):
                for c in range(NB_COLONNES):
                    y1, y2 = int(r * r_step), int((r + 1) * r_step)
                    x1, x2 = int(c * c_step), int((c + 1) * c_step)
                    tile = img_array[y1:y2, x1:x2]

                    # Transformer chaque image 28x28 en vecteur de taille 784
                    resized = np.array(Image.fromarray(tile).resize((28, 28), Image.BILINEAR))
                    X_list.append((255 - resized).flatten()) # Inversion  couleur pour une meilleure analyse
                    y_list.append(nb)
    return np.array(X_list, dtype=np.float64) / 255.0, np.array(y_list, dtype=int)  # Normalisé
