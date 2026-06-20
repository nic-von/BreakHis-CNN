import os
import glob
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image

DATA_DIR = "archive/BreaKHis_v1/BreaKHis_v1/histology_slides/breast"

# 1. Custom Dataset που καταγράφει το Patient ID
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
all_paths = glob.glob(f"{DATA_DIR}/**/*.png", recursive=True)

# Δημιουργούμε ένα λεξικό (dictionary) όπου κάθε Patient ID θα έχει τη λίστα με τις εικόνες του
patient_to_data = {}

for p in all_paths:
    filename = os.path.basename(p)
    parts = filename.split('-')
    if len(parts) >= 3:
        # Εξαγωγή του Patient ID (π.χ. "14-4659")
        patient_id = parts[0].split('_')[-1] + "-" + parts[1]
        label = 1 if "malignant" in p.lower() else 0

        if patient_id not in patient_to_data:
            patient_to_data[patient_id] = []

        # Αποθηκεύουμε το path και το label μαζί για τον συγκεκριμένο ασθενή
        patient_to_data[patient_id].append((p, label))

# Έλεγχος αν βρέθηκαν δεδομένα
if not patient_to_data:
    raise ValueError("No image files found. Please ensure the dataset path is correct.")

# Μετατρέπουμε τους μοναδικούς ασθενείς σε μια λίστα
unique_patients = list(patient_to_data.keys())

# =========================================================================
# 2. PATIENT-LEVEL SPLIT ΣΕ TRAIN / VAL / TEST (PyTorch random_split)
# =========================================================================
# Ορίζουμε τα ποσοστά (70% Train, 15% Val, 15% Test)
total_patients = len(unique_patients)
train_size = int(0.70 * total_patients)
val_size = int(0.15 * total_patients)
test_size = total_patients - train_size - val_size  # Εξασφαλίζει ότι δεν χάνεται κανένας ασθενής λόγω στρογγυλοποίησης

# Χρησιμοποιούμε το random_split του εργαστηρίου για να σπάσουμε τη λίστα των ασθενών στα 3
torch.manual_seed(42)  # Για σταθερά και αναπαραγώγιμα αποτελέσματα
train_patients, val_patients, test_patients = random_split(
    unique_patients, [train_size, val_size, test_size]
)

# 3. Συγκέντρωση των paths και labels με βάση το 3-way split των ασθενών
train_paths, train_labels = [], []
for patient in train_patients:
    for path, label in patient_to_data[patient]:
        train_paths.append(path)
        train_labels.append(label)

val_paths, val_labels = [], []
for patient in val_patients:
    for path, label in patient_to_data[patient]:
        val_paths.append(path)
        val_labels.append(label)

test_paths, test_labels = [], []
for patient in test_patients:
    for path, label in patient_to_data[patient]:
        test_paths.append(path)
        test_labels.append(label)

# Transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Δημιουργία των 3 τελικών Datasets
train_dataset = BreakHisDataset(train_paths, train_labels, transform=transform)
val_dataset = BreakHisDataset(val_paths, val_labels, transform=transform)
test_dataset = BreakHisDataset(test_paths, test_labels, transform=transform)

# Δημιουργία των 3 DataLoaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Εκτύπωση αποτελεσμάτων ελέγχου
print(f"Συνολικοί Ασθενείς στο Dataset: {total_patients}")
print(f"-> Ασθενείς ανά Split — Train: {len(train_patients)}, Val: {len(val_patients)}, Test: {len(test_patients)}")
print("-" * 50)
print(f"Συνολικές Εικόνες Train: {len(train_dataset)}")
print(f"Συνολικές Εικόνες Validation: {len(val_dataset)}")
print(f"Συνολικές Εικόνες Test: {len(test_dataset)}")