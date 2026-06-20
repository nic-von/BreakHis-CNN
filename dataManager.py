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

class BreaKHisDataManager:
    def __init__(self, data_dir, batch_size=128, num_workers=4, seed=42):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed

    # Συλλογή αρχείων
    def prepare_data(self):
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
            raise ValueError("No image files found. Please ensure the dataset path is correct.")
        else:
            unique_patients = list(patient_to_data.keys())

        # USING SCIKIT-LEARN FOR SPLITTING
        train_p, temp_p = train_test_split(unique_patients, test_size=0.30, random_state=42)
        val_p, test_p = train_test_split(temp_p, test_size=0.50, random_state=42)


        self.train_paths, self.train_labels = self.get_paths_and_labels(train_p, patient_to_data)
        self.val_paths, self.val_labels = self.get_paths_and_labels(val_p, patient_to_data)
        self.test_paths, self.test_labels = self.get_paths_and_labels(test_p, patient_to_data)

        self.total_patients = len(unique_patients)
        self.train_patients_count = len(train_p)
        self.val_patients_count = len(val_p)
        self.test_patients_count = len(test_p)

        def get_paths_and_labels(self, patient_list, p_data):
            paths, labels = [], []
            for p_id in patient_list:
                for path, label in p_data[p_id]:
                    paths.append(path)
                    labels.append(label)
            return paths, labels
        
        def get_dataloaders(self):
            # Transformations
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            # Datasets & Loaders
            self.train_dataset = BreakHisDataset(self.train_paths, self.train_labels, transform=transform)
            self.val_dataset = BreakHisDataset(self.val_paths, self.val_labels, transform=transform)
            self.test_dataset = BreakHisDataset(self.test_paths, self.test_labels, transform=transform)

            self.train_loader = DataLoader(self.train_dataset, batch_size=32, shuffle=True)
            self.val_loader = DataLoader(self.val_dataset, batch_size=32, shuffle=False)
            self.test_loader = DataLoader(self.test_dataset, batch_size=32, shuffle=False)

        def print_stats(self):
            print(f"Συνολικοί Ασθενείς στο Dataset: {self.total_patients}")
            print(f"-> Ασθενείς ανά Split — Train: {self.train_patients_count}, Val: {self.val_patients_count}, Test: {self.test_patients_count}")
            print("-" * 60)
            print(f"Συνολικές Εικόνες Train: {len(self.train_paths)}  [{self._label_distribution(self.train_labels)}]")
            print(f"Συνολικές Εικόνες Validation: {len(self.val_paths)}  [{self._label_distribution(self.val_labels)}]")
            print(f"Συνολικές Εικόνες Test: {len(self.test_paths)}  [{self._label_distribution(self.test_labels)}]")
            print("-" * 60)

            print(f"Total Patients: {len(unique_patients)}")
            print(f"Train/Val/Test Patients: {len(train_p)} / {len(val_p)} / {len(test_p)}")
            print(f"Train/Val/Test Images: {len(self.train_dataset)} / {len(self.val_dataset)} / {len(self.test_dataset)}")