import os
import numpy as np
import pandas as pd
from PIL import Image
from collections import defaultdict

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from cifar.cifarFunctions import normalize_images, flatten_images


# ==========================================================
# 1. Chargement du CSV médical
# ==========================================================

def load_medical_metadata(csv_path):
    df = pd.read_csv(csv_path)

    df["binary_pathology"] = df["pathology"].map({
        "BENIGN": 0,
        "BENIGN_WITHOUT_CALLBACK": 0,
        "MALIGNANT": 1
    })

    df = df.dropna(subset=["binary_pathology"])
    df["binary_pathology"] = df["binary_pathology"].astype(int)

    if "image view" in df.columns:
        df = df.rename(columns={"image view": "image_view"})
    df["image_view"] = df["image_view"].str.strip().str.upper()

    print("Répartition des classes médicales :")
    print(df["binary_pathology"].value_counts())

    return df


# ==========================================================
# 2. Prétraitement d'une image médicale
# ==========================================================

def convert_medical_image_to_grayscale(image):
    return image.convert("L")


def resize_medical_image(image, target_size=(256, 256)):
    return image.resize(target_size)


def preprocess_medical_image(image_path, target_size=(256, 256)):
    image = Image.open(image_path)

    image = convert_medical_image_to_grayscale(image)
    image = resize_medical_image(image, target_size)

    image_array = np.array(image)
    image_normalized = normalize_images(image_array)

    image_processed = np.expand_dims(image_normalized, axis=-1)

    return image_processed


# ==========================================================
# 3. Chargement de dicom_info.csv
# ==========================================================

def load_dicom_info(data_dir):
    dicom_path = os.path.join(data_dir, "csv", "dicom_info.csv")

    if not os.path.exists(dicom_path):
        raise FileNotFoundError(f"dicom_info.csv introuvable : {dicom_path}")

    df_dicom = pd.read_csv(dicom_path)

    print("\nColonnes dicom_info.csv :")
    print(df_dicom.columns.tolist())

    print("\nExemple PatientID :")
    print(df_dicom["PatientID"].head(10).tolist())

    print("\nExemple image_path :")
    print(df_dicom["image_path"].head(10).tolist())

    return df_dicom


# ==========================================================
# 4. Extraction du dossier patient/cas depuis le CSV
# ==========================================================

def extract_case_folder_from_csv_path(csv_path):
    """
    Exemple :
    Mass-Training_P_00001_LEFT_CC/UID/UID/000000.dcm

    devient :
    Mass-Training_P_00001_LEFT_CC
    """

    if not isinstance(csv_path, str):
        return None

    return csv_path.replace("\\", "/").split("/")[0]


# ==========================================================
# 5. Recherche du chemin réel de l'image
# ==========================================================


def find_medical_image_path(row, df_dicom, data_dir):
    """
    Retrouve le chemin absolu d'une image JPEG sur Kaggle ou en local.
    
    Args:
        row (pd.Series): Une ligne du DataFrame mass_case_description.
        df_dicom (pd.DataFrame): Le contenu du fichier dicom_info.csv.
        data_dir (str): Le chemin racine du dataset (ex: "/kaggle/input/cbis-ddsm-breast-cancer-image-dataset").
        
    Returns:
        str or None: Le chemin complet vers le fichier image s'il existe, sinon None.
    """
    # Liste des colonnes contenant potentiellement des références de chemins
    path_columns = [
        "cropped image file path",
        "image file path",
        "ROI mask file path"
    ]

    for col in path_columns:
        if col not in row or not isinstance(row[col], str):
            continue

        # 1. Extraction de l'identifiant du dossier patient (ex: Mass-Training_P_00001_LEFT_CC)
        # On normalise les slashs pour éviter les erreurs Windows/Linux[cite: 3]
        csv_path_normalized = row[col].replace("\\", "/")
        case_folder = csv_path_normalized.split("/")[0]

        if not case_folder:
            continue

        # 2. Recherche de correspondance dans dicom_info.csv via PatientID[cite: 3]
        # On utilise une recherche "contains" car les ID peuvent varier légèrement
        matches = df_dicom[
            df_dicom["PatientID"].astype(str).str.contains(case_folder, regex=False, na=False)
        ]

        if matches.empty:
            continue

        # 3. Récupération du chemin relatif de l'image JPEG
        image_rel_path = matches.iloc[0]["image_path"].replace("\\", "/")

        # 4. Construction et test des chemins probables sur l'environnement cible
        # On teste le chemin direct, le chemin sans le préfixe CBIS-DDSM, et le sous-dossier jpeg
        potential_paths = [
            os.path.join(data_dir, image_rel_path),
            os.path.join(data_dir, image_rel_path.replace("CBIS-DDSM/", "")),
            os.path.join(data_dir, "jpeg", image_rel_path.replace("CBIS-DDSM/", ""))
        ]

        for path in potential_paths:
            if os.path.exists(path):
                return path

    return None


# ==========================================================
# 6. Construction du dataset médical
# ==========================================================

def build_medical_dataset(df_metadata, image_root, target_size=(128, 128), max_images=None):
    data_dir = image_root
    df_dicom = load_dicom_info(data_dir)

    case_images = defaultdict(dict)
    case_labels = {}
    count = 0
    missing_count = 0

    for index, row in df_metadata.iterrows():
        view = row.get("image_view", "")
        if view not in ("CC", "MLO"):
            continue

        image_path = find_medical_image_path(row, df_dicom, data_dir)

        if image_path is None:
            missing_count += 1
            if missing_count <= 5:
                print("\nImage non trouvée pour la ligne :", index)
                print("patient_id :", row.get("patient_id", "colonne absente"))
                print("image file path :", row.get("image file path", "colonne absente"))
                print("cropped image file path :", row.get("cropped image file path", "colonne absente"))
            continue

        try:
            image = preprocess_medical_image(image_path, target_size=target_size)
        except Exception as e:
            print(f"Image ignorée : {image_path}")
            print("Erreur :", e)
            continue

        key = f"{row.get('patient_id')}|{row.get('left or right breast')}|{row.get('abnormality id')}"
        if view not in case_images[key]:
            case_images[key][view] = image
            case_labels[key] = int(row["binary_pathology"])

        count += 1
        if count % 10 == 0:
            print(f"{count} images chargées...")

        if max_images is not None and count >= max_images:
            break

    X_cc, X_mlo, y = [], [], []
    for key, views in case_images.items():
        if "CC" in views and "MLO" in views:
            X_cc.append(views["CC"])
            X_mlo.append(views["MLO"])
            y.append(case_labels[key])

    X_cc  = np.array(X_cc)
    X_mlo = np.array(X_mlo)
    y     = np.array(y, dtype=int)

    print("\nRésumé construction dataset médical :")
    print("Nombre d'images chargées :", count)
    print("Nombre de lignes sans image trouvée :", missing_count)
    print("Paires CC+MLO valides :", len(y))
    print("Shape X_cc :", X_cc.shape)
    print("Shape X_mlo :", X_mlo.shape)
    print("Shape y :", y.shape)

    return X_cc, X_mlo, y


# ==========================================================
# 7. Séparation train/test
# ==========================================================

def split_medical_dataset(X_cc, X_mlo, y, test_size=0.2):
    indices = np.arange(len(y))
    idx_train, idx_test = train_test_split(
        indices, test_size=test_size, random_state=42, stratify=y
    )
    return (
        X_cc[idx_train], X_mlo[idx_train], y[idx_train],
        X_cc[idx_test],  X_mlo[idx_test],  y[idx_test]
    )


# ==========================================================
# 8. Aplatissement pour modèles vectoriels
# ==========================================================

def flatten_medical_images(X_cc, X_mlo):
    """Concatène les deux vues aplaties pour les modèles vectoriels (N, 2*H*W)."""
    return np.concatenate([flatten_images(X_cc), flatten_images(X_mlo)], axis=1)


# ==========================================================
# 9. Métriques binaires
# ==========================================================

def compute_binary_classification_metrics(y_true, y_pred):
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