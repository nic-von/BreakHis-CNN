import os
import glob
import torch
import random
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split

DATA_DIR = "archive/BreaKHis_v1/BreaKHis_v1/histology_slides/breast"
IMG_SIZE = 224 
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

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
    def __init__(self, data_dir=DATA_DIR, batch_size=64, num_workers=4, base_seed=0, magnification=0):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = base_seed
        self.magnification = magnification

    def prepare_data(self):
        all_paths = glob.glob(os.path.join(self.data_dir, "**", "*.png"), recursive=True)

        if(self.magnification != 0):
            all_paths = [p for p in all_paths if f"{self.magnification}X" in p or f"{self.magnification}x" in p]
            if len(all_paths) == 0:
                print(f"WARNING: No images found for magnification {self.magnification}X. Please check the dataset path and magnification value.")
                raise ValueError(f"No images found for magnification {self.magnification}X.")
            print(f"Χρήση μόνο magnification: {self.magnification}X")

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
        
        unique_patients = list(patient_to_data.keys())
        patient_labels = [patient_to_data[p][0][1] for p in unique_patients]

        best_score = float("inf")
        best_split = None

        for seed in range(self.seed, self.seed + 100):
            train_p, temp_p, train_y, temp_y = train_test_split(
                unique_patients,
                patient_labels,
                test_size=0.30,
                random_state=seed,
                stratify=patient_labels
            )

            val_p, test_p, val_y, test_y = train_test_split(
                temp_p,
                temp_y,
                test_size=0.50,
                random_state=seed,
                stratify=temp_y
            )

            score = self.split_score(train_p, val_p, test_p, patient_to_data)

            if score < best_score:
                best_score = score
                best_split = (train_p, val_p, test_p, seed)

        train_p, val_p, test_p, best_seed = best_split

        print(f"Best split seed: {best_seed} | score: {best_score:.4f}")

        self.train_paths, self.train_labels = self.get_paths_and_labels(train_p, patient_to_data)
        self.val_paths, self.val_labels = self.get_paths_and_labels(val_p, patient_to_data)
        self.test_paths, self.test_labels = self.get_paths_and_labels(test_p, patient_to_data)

        self.total_patients = len(unique_patients)
        self.train_patients_count = len(train_p)
        self.val_patients_count = len(val_p)
        self.test_patients_count = len(test_p)

    def get_image_labels(self,patient_list, patient_to_data):
        labels = []
        for p_id in patient_list:
            labels.extend([label for _, label in patient_to_data[p_id]])
        return labels


    def malignant_ratio(self, labels):
        if len(labels) == 0:
            return 0.0
        return sum(labels) / len(labels)


    def split_score(self,train_p, val_p, test_p, patient_to_data):
        train_labels = self.get_image_labels(train_p, patient_to_data)
        val_labels = self.get_image_labels(val_p, patient_to_data)
        test_labels = self.get_image_labels(test_p, patient_to_data)

        total_images = len(train_labels) + len(val_labels) + len(test_labels)
        total_labels = train_labels + val_labels + test_labels

        target_ratio = self.malignant_ratio(total_labels)

        train_ratio = self.malignant_ratio(train_labels)
        val_ratio = self.malignant_ratio(val_labels)
        test_ratio = self.malignant_ratio(test_labels)

        train_size = len(train_labels) / total_images
        val_size = len(val_labels) / total_images
        test_size = len(test_labels) / total_images

        # Θέλουμε περίπου 70/15/15 split και παρόμοιο malignant ratio σε όλα τα splits
        ratio_error = (
            abs(train_ratio - target_ratio) +
            abs(val_ratio - target_ratio) +
            abs(test_ratio - target_ratio)
        )

        size_error = (
            abs(train_size - 0.70) +
            abs(val_size - 0.15) +
            abs(test_size - 0.15)
        )

        return ratio_error + 0.5 * size_error


    def get_paths_and_labels(self, patient_list, p_data):
        paths, labels = [], []
        for p_id in patient_list:
            for path, label in p_data[p_id]:
                paths.append(path)
                labels.append(label)
        return paths, labels
        
    def get_dataloaders(self):
        train_transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])

        val_transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
        
        self.train_dataset = BreakHisDataset(self.train_paths, self.train_labels, transform=train_transform)
        self.val_dataset = BreakHisDataset(self.val_paths, self.val_labels, transform=val_transform)
        self.test_dataset = BreakHisDataset(self.test_paths, self.test_labels, transform=val_transform)

#---------------------------------------------------------------------------------
#   KWARGS για DataLoaders: pin_memory, persistent_workers, prefetch_factor
#---------------------------------------------------------------------------------
        pin_memory = torch.cuda.is_available()
        # persistent_workers + μικρό prefetch: οι workers δεν ξαναδημιουργούνται κάθε epoch
        # (σημαντικό σε Windows) χωρίς να φουσκώνει η RAM από τεράστια prefetch buffers.
        train_kwargs = dict(num_workers=self.num_workers, pin_memory=pin_memory)
        if self.num_workers > 0:
            train_kwargs.update(persistent_workers=True, prefetch_factor=2)

        # Το test τρέχει μία φορά στο τέλος: λίγοι, μη-persistent workers ώστε να μην
        # κρατιούνται ζωντανές διεργασίες (απέτρεψε το WinError 1455 / paging file).
        eval_workers = min(2, self.num_workers)
        eval_kwargs = dict(num_workers=eval_workers, pin_memory=True)
        if eval_workers > 0:
            eval_kwargs.update(prefetch_factor=2)
#---------------------------------------------------------------------------------

        self.train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, **train_kwargs)
        self.val_loader = DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, **eval_kwargs)
        self.test_loader = DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, **eval_kwargs)

    def _label_distribution(self, labels):
        neg = labels.count(0)
        pos = labels.count(1)
        return f"Benign: {neg}, Malignant: {pos}"

    def print_stats(self):
        print(f"Συνολικοί Ασθενείς στο Dataset: {self.total_patients}")
        print(f"-> Ασθενείς ανά Split — Train: {self.train_patients_count}, Val: {self.val_patients_count}, Test: {self.test_patients_count}")
        print("-" * 60)
        print(f"Συνολικές Εικόνες Train: {len(self.train_paths)}  [{self._label_distribution(self.train_labels)}]")
        print(f"Συνολικές Εικόνες Validation: {len(self.val_paths)}  [{self._label_distribution(self.val_labels)}]")
        print(f"Συνολικές Εικόνες Test: {len(self.test_paths)}  [{self._label_distribution(self.test_labels)}]")
        print("-" * 60)

#==================================================================================
#SECTION FOR THE ENCODER AND SSL MODEL

#----------------------------------------------------------------------------------


class SimCLRDataset(Dataset):
    """
    Dataset για self-supervised learning.
    Για κάθε εικόνα επιστρέφει δύο διαφορετικές augmented εκδοχές.
    Δεν χρησιμοποιεί labels.
    """

    def __init__(self, file_paths, transform):
        self.file_paths = file_paths
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = self.file_paths[idx]
        image = Image.open(img_path).convert("RGB")

        view1 = self.transform(image)
        view2 = self.transform(image)

        return view1, view2
    
#-------------------------------------------------------------
# Helper fuction to create a DataLoader for SimCLR pretraining    
def get_simclr_loader(file_paths, batch_size=64, num_workers=4):
    simclr_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(
            brightness=0.4,
            contrast=0.4,
            saturation=0.4,
            hue=0.1
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    dataset = SimCLRDataset(file_paths, transform=simclr_transform)

    pin_memory = torch.cuda.is_available()

    kwargs = dict(
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    if num_workers > 0:
        kwargs.update(persistent_workers=True, prefetch_factor=2)

    loader = DataLoader(dataset, **kwargs)

    return loader