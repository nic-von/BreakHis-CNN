import os
import glob
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split

DATA_DIR = "archive/BreaKHis_v1/BreaKHis_v1/histology_slides/breast"

# 1. Custom Dataset
class BreakHisDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = self.file_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)

# Συλλογή αρχείων
all_paths = glob.glob(os.path.join(DATA_DIR, "**", "*.png"), recursive=True)

# Mapping Patient IDs to data
patient_to_data = {}
for p in all_paths:
    filename = os.path.basename(p)
    parts = filename.split('-')
    if len(parts) >= 3:
        patient_id = parts[1] + "-" + parts[2]
        label = 1 if "malignant" in p.lower() else 0
        if patient_id not in patient_to_data:
            patient_to_data[patient_id] = []
        patient_to_data[patient_id].append((p, label))

if not patient_to_data:
    print("WARNING: No data found. Ensure the data directory exists and contains .png files.")
else:
    unique_patients = list(patient_to_data.keys())

    # =========================================================================
    # USING SCIKIT-LEARN FOR SPLITTING
    # =========================================================================
    # Split 1: Train vs Temporary (30% for Val+Test)
    train_p, temp_p = train_test_split(unique_patients, test_size=0.30, random_state=42)
    
    # Split 2: Val vs Test (Split the 30% into 15%/15%)
    val_p, test_p = train_test_split(temp_p, test_size=0.50, random_state=42)

    def get_paths_and_labels(patient_list):
        paths, labels = [], []
        for p_id in patient_list:
            for path, label in patient_to_data[p_id]:
                paths.append(path)
                labels.append(label)
        return paths, labels

    train_paths, train_labels = get_paths_and_labels(train_p)
    val_paths, val_labels = get_paths_and_labels(val_p)
    test_paths, test_labels = get_paths_and_labels(test_p)

    # Transformations
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Datasets & Loaders
    train_dataset = BreakHisDataset(train_paths, train_labels, transform=transform)
    val_dataset = BreakHisDataset(val_paths, val_labels, transform=transform)
    test_dataset = BreakHisDataset(test_paths, test_labels, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    print(f"Total Patients: {len(unique_patients)}")
    print(f"Train/Val/Test Patients: {len(train_p)} / {len(val_p)} / {len(test_p)}")
    print(f"Train/Val/Test Images: {len(train_dataset)} / {len(val_dataset)} / {len(test_dataset)}")