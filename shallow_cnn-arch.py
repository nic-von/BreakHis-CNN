import os

# ΣΗΜΑΝΤΙΚΟ: πρέπει να μπει ΠΡΙΝ από numpy/torch.
# Σε μηχάνημα με πολλούς πυρήνες, κάθε διεργασία (κύρια + κάθε DataLoader worker)
# ξεκινάει από έναν thread pool BLAS/OpenMP ανά πυρήνα. Με 12 πυρήνες και 4 workers
# αυτό γίνεται ~48 threads που γεμίζουν CPU/RAM και προκαλούν αποτυχίες μνήμης.
# Περιορίζουμε τα threads ανά διεργασία ώστε το φορτίο να μείνει λογικό.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import sys
import gc
import glob
import numpy as np

# Εξασφάλιση UTF-8 εξόδου (τα ελληνικά μηνύματα σπάνε σε κονσόλες cp1252 στα Windows)
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import torch.nn as nn
import torch.optim as optim

import matplotlib
matplotlib.use("Agg")  # Αποθήκευση σε αρχείο (λειτουργεί χωρίς παράθυρο/GUI)
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

# Παγκόσμιες ρυθμίσεις
IMG_SIZE = 224  # Το μέγεθος εισόδου για το οποίο είναι σχεδιασμένα τα δίκτυα
CLASS_NAMES = ["Benign", "Malignant"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def denormalize(tensor):
    """Αναιρεί την κανονικοποίηση ImageNet ώστε η εικόνα να είναι εμφανίσιμη."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = tensor.cpu() * std + mean
    return img.clamp(0, 1).permute(1, 2, 0).numpy()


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

class CustomDeepCNN(nn.Module):
    def __init__(self):
        super(CustomDeepCNN, self).__init__()

        # 1ο Block: Είσοδος (3, 224, 224) -> Έξοδος (32, 112, 112)
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.shortcut1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(32)
        )

        # 2ο Block: Έξοδος (64, 56, 56)
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.shortcut2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(64)
        )

        # 3ο Block: Έξοδος (128, 28, 28)
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.shortcut3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(128)
        )

        # 4ο Block: Έξοδος (256, 14, 14)
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.shortcut4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(256)
        )

        # Πλήρως Διασυνδεδεμένο Επίπεδο (Classifier)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 2) # 2 κλάσεις: Benign, Malignant
        )

        # Κοινό ReLU για χρήση μετά την πρόσθεση των residual connections
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.block1(x) + self.shortcut1(x))
        x = self.relu(self.block2(x) + self.shortcut2(x))
        x = self.relu(self.block3(x) + self.shortcut3(x))
        x = self.relu(self.block4(x) + self.shortcut4(x))
        x = self.classifier(x)
        return x



class ShallowCNN(nn.Module):
    """Ρηχό δίκτυο: μόνο 2 συνελικτικά blocks (σε αντίθεση με τα 6 conv του βαθιού).
    Κρατάει χωρικά χαρακτηριστικά 4x4 (αντί να τα συμπιέζει σε 1x1) ώστε να έχει
    πραγματική χωρητικότητα μάθησης χωρίς να γίνεται «βαθύ»."""

    def __init__(self):
        super(ShallowCNN, self).__init__()
        # 1ο Block: (3, 224, 224) -> (32, 112, 112)
        # 2ο Block: -> (64, 56, 56)
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )

        # Πλήρως Διασυνδεδεμένο Επίπεδο (Dense)
        # AdaptiveAvgPool σε 4x4 -> κρατάει 64*4*4 = 1024 χαρακτηριστικά
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 2) # 2 κλάσεις: Benign, Malignant
        )


    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

class BreaKHisDataManager:
    def __init__(self, data_dir, batch_size=128, num_workers=4, seed=42):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed

    def prepare_data(self):
        all_paths = glob.glob(f"{self.data_dir}/**/*.png", recursive=True)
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
            raise ValueError("No image files found. Please ensure the dataset path is correct.")

        unique_patients = list(patient_to_data.keys())
        total_patients = len(unique_patients)
        train_size = int(0.70 * total_patients)
        val_size = int(0.15 * total_patients)
        test_size = total_patients - train_size - val_size

        # Αναπαραγώγιμος διαχωρισμός (ανά ασθενή, ώστε να μην υπάρχει διαρροή)
        generator = torch.Generator().manual_seed(self.seed)
        train_patients, val_patients, test_patients = random_split(
            unique_patients, [train_size, val_size, test_size], generator=generator
        )

        self.train_paths, self.train_labels = self._extract_paths_labels(train_patients, patient_to_data)
        self.val_paths, self.val_labels = self._extract_paths_labels(val_patients, patient_to_data)
        self.test_paths, self.test_labels = self._extract_paths_labels(test_patients, patient_to_data)

        self.total_patients = total_patients
        self.train_patients_count = len(train_patients)
        self.val_patients_count = len(val_patients)
        self.test_patients_count = len(test_patients)

    def _extract_paths_labels(self, patients, patient_to_data):
        paths, labels = [], []
        for patient in patients:
            for path, label in patient_to_data[patient]:
                paths.append(path)
                labels.append(label)
        return paths, labels

    def get_class_weights(self):
        """Βάρη κλάσεων για αντιστάθμιση της ανισορροπίας (Benign ~31% / Malignant ~69%)."""
        labels = np.array(self.train_labels)
        counts = np.bincount(labels, minlength=len(CLASS_NAMES))
        weights = counts.sum() / (len(CLASS_NAMES) * np.maximum(counts, 1))
        return torch.tensor(weights, dtype=torch.float32)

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

        test_transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])

        self.train_dataset = BreakHisDataset(self.train_paths, self.train_labels, transform=train_transform)
        self.val_dataset = BreakHisDataset(self.val_paths, self.val_labels, transform=test_transform)
        self.test_dataset = BreakHisDataset(self.test_paths, self.test_labels, transform=test_transform)

        # persistent_workers + μικρό prefetch: οι workers δεν ξαναδημιουργούνται κάθε epoch
        # (σημαντικό σε Windows) χωρίς να φουσκώνει η RAM από τεράστια prefetch buffers.
        train_kwargs = dict(num_workers=self.num_workers, pin_memory=True)
        if self.num_workers > 0:
            train_kwargs.update(persistent_workers=True, prefetch_factor=2)

        # Το test τρέχει μία φορά στο τέλος: λίγοι, μη-persistent workers ώστε να μην
        # κρατιούνται ζωντανές διεργασίες (απέτρεψε το WinError 1455 / paging file).
        eval_workers = min(2, self.num_workers)
        eval_kwargs = dict(num_workers=eval_workers, pin_memory=True)
        if eval_workers > 0:
            eval_kwargs.update(prefetch_factor=2)

        train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True,
                                  drop_last=True, **train_kwargs)
        val_loader = DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, **eval_kwargs)
        test_loader = DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, **eval_kwargs)

        return train_loader, val_loader, test_loader

    @staticmethod
    def _label_distribution(labels):
        counts = np.bincount(np.array(labels), minlength=len(CLASS_NAMES))
        total = counts.sum()
        return ", ".join(f"{CLASS_NAMES[i]}: {counts[i]} ({100*counts[i]/total:.1f}%)"
                         for i in range(len(CLASS_NAMES)))

    def print_stats(self):
        print(f"Συνολικοί Ασθενείς στο Dataset: {self.total_patients}")
        print(f"-> Ασθενείς ανά Split — Train: {self.train_patients_count}, Val: {self.val_patients_count}, Test: {self.test_patients_count}")
        print("-" * 60)
        print(f"Συνολικές Εικόνες Train: {len(self.train_paths)}  [{self._label_distribution(self.train_labels)}]")
        print(f"Συνολικές Εικόνες Validation: {len(self.val_paths)}  [{self._label_distribution(self.val_labels)}]")
        print(f"Συνολικές Εικόνες Test: {len(self.test_paths)}  [{self._label_distribution(self.test_labels)}]")
        print("-" * 60)

    def visualize_samples(self, n=8, save_path="loaded_samples.png"):
        """Εμφανίζει/αποθηκεύει δείγμα φορτωμένων εικόνων (μετά τα transforms) με τις ετικέτες τους."""
        dataset = self.train_dataset
        idxs = np.random.choice(len(dataset), size=min(n, len(dataset)), replace=False)

        cols = 4
        rows = (len(idxs) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
        axes = np.array(axes).reshape(-1)

        for ax, idx in zip(axes, idxs):
            image, label = dataset[idx]
            ax.imshow(denormalize(image))
            ax.set_title(CLASS_NAMES[label.item()], fontsize=11)
            ax.axis("off")
        for ax in axes[len(idxs):]:
            ax.axis("off")

        fig.suptitle("Δείγμα φορτωμένων εικόνων εκπαίδευσης (μετά τα transforms)", fontsize=13)
        fig.tight_layout()
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"-> Αποθηκεύτηκε δείγμα φορτωμένων εικόνων στο: {os.path.abspath(save_path)}")


class ModelTrainer:
    def __init__(self, model, train_loader, val_loader, learning_rate=1e-3, num_epochs=20,
                 class_weights=None, checkpoint_path="best_model.pth"):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_epochs = num_epochs
        self.checkpoint_path = checkpoint_path
        self.best_val_acc = 0.0

        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch cannot detect your GPU! Please check your PyTorch CUDA installation.")

        self.device = torch.device("cuda")
        print(f"Επιτυχής σύνδεση με GPU: {torch.cuda.get_device_name(0)}")

        # Περιορισμός των CPU threads της κύριας διεργασίας: η βαριά δουλειά γίνεται στη
        # GPU, οπότε δεν χρειάζονται 12 threads — έτσι μειώνεται το φορτίο CPU/RAM.
        torch.set_num_threads(4)

        # 1. Ενεργοποίηση CuDNN Benchmark για βελτιστοποίηση των Convolutions
        torch.backends.cudnn.benchmark = True
        # 2. Αρχικοποίηση του Scaler για το Automatic Mixed Precision (AMP)
        self.scaler = torch.amp.GradScaler('cuda')

        # 3. channels_last: καλύτερη απόδοση Tensor Cores με AMP
        self.model = self.model.to(self.device, memory_format=torch.channels_last)

        weight = class_weights.to(self.device) if class_weights is not None else None
        self.criterion = nn.CrossEntropyLoss(weight=weight)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=1e-2)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', patience=2, factor=0.5)

    def train(self):
        print(f"Ξεκινάει η εκπαίδευση στο {self.device}...")

        for epoch in range(self.num_epochs):
            train_loss, train_acc = self._train_epoch()
            val_loss, val_acc = self._evaluate(self.val_loader)

            self.scheduler.step(val_loss)

            # Αποθήκευση του καλύτερου μοντέλου (βάσει val accuracy)
            flag = ""
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                torch.save(self.model.state_dict(), self.checkpoint_path)
                flag = "  <-- best (saved)"

            print(f"Epoch [{epoch+1}/{self.num_epochs}] "
                  f"Train Loss: {train_loss:.4f} - Train Acc: {train_acc:.2f}% | "
                  f"Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.2f}%{flag}")

        print(f"\nΟλοκληρώθηκε. Καλύτερο Val Acc: {self.best_val_acc:.2f}% "
              f"(αποθηκεύτηκε στο {os.path.abspath(self.checkpoint_path)})")
        # Επαναφορά των βαρών του καλύτερου μοντέλου
        self.model.load_state_dict(torch.load(self.checkpoint_path))
        return self.model

    def _train_epoch(self):
        self.model.train()
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in self.train_loader:
            # 3. Asynchronous μεταφορά δεδομένων στην VRAM
            images = images.to(self.device, non_blocking=True, memory_format=torch.channels_last)
            labels = labels.to(self.device, non_blocking=True)

            # Πιο γρήγορος μηδενισμός των gradients
            self.optimizer.zero_grad(set_to_none=True)

            # 4. Εκτέλεση Forward και Loss με Automatic Mixed Precision (FP16/FP32)
            with torch.amp.autocast('cuda'):
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        return running_loss / len(self.train_loader), 100 * correct / total

    def _evaluate(self, dataloader):
        self.model.eval()
        val_loss, correct, total = 0.0, 0, 0

        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(self.device, non_blocking=True, memory_format=torch.channels_last)
                labels = labels.to(self.device, non_blocking=True)

                with torch.amp.autocast('cuda'):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        return val_loss / len(dataloader), 100 * correct / total


class ModelTester:
    """Αξιολόγηση του εκπαιδευμένου μοντέλου στο test set + οπτικά παραδείγματα."""

    def __init__(self, model, test_loader, test_dataset, device=None):
        self.model = model
        self.test_loader = test_loader
        self.test_dataset = test_dataset
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        all_preds, all_labels = [], []

        for images, labels in self.test_loader:
            images = images.to(self.device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=self.device.type == 'cuda'):
                outputs = self.model(images)
            preds = torch.max(outputs, 1)[1]
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        acc = 100 * (all_preds == all_labels).mean()

        print("\n" + "=" * 60)
        print("ΑΠΟΤΕΛΕΣΜΑΤΑ ΣΤΟ TEST SET")
        print("=" * 60)
        print(f"Test Accuracy: {acc:.2f}%  ({(all_preds == all_labels).sum()}/{len(all_labels)})")
        print("\nConfusion Matrix (γραμμές = αληθινό, στήλες = πρόβλεψη):")
        cm = confusion_matrix(all_labels, all_preds, labels=range(len(CLASS_NAMES)))
        header = "              " + "".join(f"{name:>12}" for name in CLASS_NAMES)
        print(header)
        for i, name in enumerate(CLASS_NAMES):
            print(f"{name:>12}  " + "".join(f"{v:>12}" for v in cm[i]))
        print("\nClassification Report:")
        print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES,
                                     digits=4, zero_division=0))

        self._save_confusion_matrix(cm)
        return acc, cm

    def _save_confusion_matrix(self, cm, save_path="confusion_matrix.png"):
        fig, ax = plt.subplots(figsize=(5, 4.5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(CLASS_NAMES)), labels=CLASS_NAMES)
        ax.set_yticks(range(len(CLASS_NAMES)), labels=CLASS_NAMES)
        ax.set_xlabel("Πρόβλεψη")
        ax.set_ylabel("Αληθινό")
        ax.set_title("Confusion Matrix (Test)")
        thresh = cm.max() / 2.0
        for i in range(len(CLASS_NAMES)):
            for j in range(len(CLASS_NAMES)):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black", fontsize=13)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"-> Αποθηκεύτηκε confusion matrix στο: {os.path.abspath(save_path)}")

    @torch.no_grad()
    def show_examples(self, n=8, save_path="test_predictions.png"):
        """Επιλέγει τυχαίες test εικόνες, τις ταξινομεί και αποθηκεύει εικόνα με Πρόβλεψη vs Αληθινό."""
        self.model.eval()
        idxs = np.random.choice(len(self.test_dataset), size=min(n, len(self.test_dataset)), replace=False)

        cols = 4
        rows = (len(idxs) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.2))
        axes = np.array(axes).reshape(-1)

        for ax, idx in zip(axes, idxs):
            image, label = self.test_dataset[idx]
            inp = image.unsqueeze(0).to(self.device)
            with torch.amp.autocast('cuda', enabled=self.device.type == 'cuda'):
                output = self.model(inp)
            probs = torch.softmax(output, dim=1)[0]
            pred = int(torch.argmax(probs))
            true = label.item()

            ax.imshow(denormalize(image))
            color = "green" if pred == true else "red"
            ax.set_title(f"Pred: {CLASS_NAMES[pred]} ({probs[pred]*100:.0f}%)\nTrue: {CLASS_NAMES[true]}",
                         color=color, fontsize=10)
            ax.axis("off")
        for ax in axes[len(idxs):]:
            ax.axis("off")

        fig.suptitle("Παραδείγματα προβλέψεων στο Test set (πράσινο=σωστό, κόκκινο=λάθος)", fontsize=12)
        fig.tight_layout()
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"-> Αποθηκεύτηκαν παραδείγματα προβλέψεων στο: {os.path.abspath(save_path)}")


if __name__ == '__main__':
    DATA_DIR = "archive/BreaKHis_v1/BreaKHis_v1/histology_slides/breast"

    # 1. Αρχικοποίηση μοντέλου
    #model = ShallowCNN()
    model = CustomDeepCNN()

    # Μέτρια batch: αρκετά μεγάλο για ταχύτητα, αρκετά μικρό ώστε να μην φουσκώνει η RAM
    batch = 256 if isinstance(model, ShallowCNN) else 32

    # 2. Προετοιμασία δεδομένων
    data_manager = BreaKHisDataManager(data_dir=DATA_DIR, batch_size=batch)
    data_manager.prepare_data()
    data_manager.print_stats()
    train_loader, val_loader, test_loader = data_manager.get_dataloaders()

    # 2β. Οπτικοποίηση φορτωμένων δεδομένων
    data_manager.visualize_samples(n=8)

    # 3. Εκπαίδευση μοντέλου (LR 1e-3 για Adam + βάρη κλάσεων για την ανισορροπία)
    trainer = ModelTrainer(
        model, train_loader, val_loader,
        learning_rate=0.05, num_epochs=10,
        class_weights=data_manager.get_class_weights(),
    )
    best_model = trainer.train()

    # 3β. Απελευθέρωση των workers του train/val πριν το test, ώστε να μην εξαντλείται
    # η μνήμη/page file όταν ο test loader ξεκινάει νέες διεργασίες (WinError 1455).
    del trainer, train_loader, val_loader
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Αξιολόγηση στο test set + παραδείγματα
    tester = ModelTester(best_model, test_loader, data_manager.test_dataset)
    tester.evaluate()
    tester.show_examples(n=8)
