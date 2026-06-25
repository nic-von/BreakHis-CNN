import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, classification_report, balanced_accuracy_score

CLASS_NAMES = ["Benign", "Malignant"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

class ModelTrainer:
    def __init__(self, model, train_loader, val_loader, learning_rate=1e-3, num_epochs=20,
                 class_weights=None, save_path=None, balanced_validation_path="best_balanced_model.pth", last_model_path="last_model.pth",
                 best_validation_path="best_validation_model.pth", early_stopping=7):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_epochs = num_epochs
        self.save_path = save_path
        self.balanced_validation_path = balanced_validation_path
        self.last_model_path = last_model_path
        self.best_validation_path = best_validation_path
        self.best_val_acc = 0.0
        self.best_val_balanced_acc = 0.0
        self.epochs_without_improvement = 0
        self.early_stopping_patience = early_stopping
        self.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_balanced_acc": []}

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self.device.type == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            torch.backends.cudnn.benchmark = True
            self.scaler = torch.amp.GradScaler("cuda")
        else:
            print("Χρήση CPU")
            self.scaler = None

        # Περιορισμός των CPU threads της κύριας διεργασίας
        torch.set_num_threads(4)

        # 1. Ενεργοποίηση CuDNN Benchmark
        torch.backends.cudnn.benchmark = True
        # 2. Αρχικοποίηση του Scaler για το Automatic Mixed Precision (AMP)
        self.scaler = torch.amp.GradScaler('cuda')

        # 3. channels_last για βελτιστοποίηση Tensor Cores
        self.model = self.model.to(self.device, memory_format=torch.channels_last)

        weight = class_weights.to(self.device) if class_weights is not None else None
        self.criterion = nn.CrossEntropyLoss(weight=weight)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=1e-2)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='max', patience=3, factor=0.5,  min_lr=1e-6)

    def train(self):
        print(f"Ξεκινάει η εκπαίδευση στο {self.device}...")

        for epoch in range(self.num_epochs):
            train_loss, train_acc = self._train_epoch()
            val_loss, val_acc, val_bal_acc = self._evaluate(self.val_loader)
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            self.history["val_balanced_acc"].append(val_bal_acc)
            self.scheduler.step(val_bal_acc)  # Προσαρμογή του learning rate βάσει Balanced Accuracy

#=============================================================================
            # Αποθήκευση του καλύτερου μοντέλου βάσει Balanced Accuracy και Accuracy στο validation set
            # Αποθήκευση του τελευταίου μοντέλου κάθε epoch για ασφάλεια (μπορεί να διακόψει το training)
            
            flag_parts = []

            if val_bal_acc > self.best_val_balanced_acc:
                self.best_val_balanced_acc = val_bal_acc
                torch.save(self.model.state_dict(), self.save_path + "/" + self.balanced_validation_path)
                self.epochs_without_improvement = 0  
                flag_parts.append("best balanced validation saved")
            else:
                self.epochs_without_improvement += 1
                if self.epochs_without_improvement >= self.early_stopping_patience:
                    print(f"\nEarly stopping: Δεν υπήρξε βελτίωση στο validation για {self.early_stopping_patience} συνεχόμενα epochs.")
                    break

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                torch.save(self.model.state_dict(), self.save_path + "/" + self.best_validation_path)
                flag_parts.append("best validation saved")

            flag = ""
            if flag_parts:
                flag = "  <-- " + " + ".join(flag_parts)

            print(f"Epoch [{epoch+1}/{self.num_epochs}] "
                  f"Train Loss: {train_loss:.4f} - Train Acc: {train_acc:.2f}% | "
                  f"Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.2f}% - Val Balanced Acc: {val_bal_acc:.2f}%{flag}")

        torch.save(self.model.state_dict(), self.save_path + "/" + self.last_model_path)
#================================================================================

        print(f"\nΟλοκληρώθηκε. Καλύτερο Val Acc: {self.best_val_acc:.2f}% "
              f"(αποθηκεύτηκε στο {os.path.abspath(self.save_path + '/' + self.best_validation_path)})")
        
        print(f"\nΟλοκληρώθηκε. Καλύτερο Val Balanced Acc: {self.best_val_balanced_acc:.2f}% "
              f"(αποθηκεύτηκε στο {os.path.abspath(self.save_path + '/' + self.balanced_validation_path)})")

        print(f"Τελευταίο μοντέλο αποθηκεύτηκε στο: {os.path.abspath(self.save_path + '/' + self.last_model_path)}")

        # Επαναφορά των βαρών του καλύτερου μοντέλου
        self.model.load_state_dict(torch.load(self.save_path + '/' + self.balanced_validation_path))
        return self.model

    def _train_epoch(self):
        self.model.train()
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in self.train_loader:
            # Asynchronous μεταφορά δεδομένων στην VRAM
            images = images.to(self.device, non_blocking=True, memory_format=torch.channels_last)
            labels = labels.to(self.device, non_blocking=True)

            # Πιο γρήγορος μηδενισμός των gradients
            self.optimizer.zero_grad(set_to_none=True)

            # Εκτέλεση Forward και Loss με Automatic Mixed Precision (AMP)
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
        all_preds, all_labels = [], []

        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(self.device, non_blocking=True, memory_format=torch.channels_last)
                labels = labels.to(self.device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)

                val_loss += loss.item()

                _, predicted = torch.max(outputs, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        avg_loss = val_loss / len(dataloader)
        acc = 100 * correct / total
        bal_acc = 100 * balanced_accuracy_score(all_labels, all_preds)

        return avg_loss, acc, bal_acc
    
    def plot_history(self, save_path=None):
        if save_path is None:
            save_path = self.save_path + "/training_curves.png"
        else: save_path = os.path.join(save_path, "training_curves.png")
        epochs = range(1, len(self.history["train_loss"]) + 1)

        plt.figure(figsize=(10, 4))

        # Loss curve
        plt.subplot(1, 2, 1)
        plt.plot(epochs, self.history["train_loss"], label="Train Loss")
        plt.plot(epochs, self.history["val_loss"], label="Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training / Validation Loss")
        plt.legend()
        plt.grid(True)

        # Accuracy curve
        plt.subplot(1, 2, 2)
        plt.plot(epochs, self.history["train_acc"], label="Train Accuracy")
        plt.plot(epochs, self.history["val_acc"], label="Validation Accuracy")
        plt.plot(epochs, self.history["val_balanced_acc"], label="Validation Balanced Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        plt.title("Training / Validation Accuracy")
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close()

        print(f"-> Αποθηκεύτηκαν τα training curves στο: {os.path.abspath(save_path)}")
        

#==================================================================================
#SECTION FOR THE ENCODER AND SSL MODEL

#----------------------------------------------------------------------------------


class NTXentLoss(nn.Module):
    """
    Contrastive loss τύπου SimCLR.
    Θετικά ζεύγη: δύο augmentations της ίδιας εικόνας.
    Αρνητικά ζεύγη: όλες οι υπόλοιπες εικόνες του batch.
    """

    def __init__(self, temperature=0.5):
        super(NTXentLoss, self).__init__()
        self.temperature = temperature

    def forward(self, z_i, z_j):
        batch_size = z_i.size(0)

        z = torch.cat([z_i, z_j], dim=0)
        z = F.normalize(z, dim=1)

        similarity_matrix = torch.matmul(z, z.T) / self.temperature

        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
        similarity_matrix = similarity_matrix.masked_fill(mask, -9e15)

        positives = torch.cat([
            torch.diag(similarity_matrix, batch_size),
            torch.diag(similarity_matrix, -batch_size)
        ], dim=0)

        numerator = torch.exp(positives)
        denominator = torch.exp(similarity_matrix).sum(dim=1)

        loss = -torch.log(numerator / denominator)
        return loss.mean()
    
#-------------------------------------------------------------
# τo self-supervised pretraining και fine-tuning μοντέλο    

class SimCLRTrainer:
    """
    Trainer για self-supervised pretraining.
    Εκπαιδεύει μόνο encoder + projection head, χωρίς labels.
    """

    def __init__(
        self,
        model,
        ssl_loader,
        learning_rate=1e-4,
        num_epochs=50,
        temperature=0.5,
        save_path="pretrained_encoder.pth"
    ):
        self.model = model
        self.ssl_loader = ssl_loader
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.save_path = save_path

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)

        self.criterion = NTXentLoss(temperature=temperature)
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=1e-2
        )

    def train(self):
        print(f"Ξεκινάει self-supervised pretraining στο {self.device}...")

        for epoch in range(self.num_epochs):
            self.model.train()
            running_loss = 0.0

            for view1, view2 in self.ssl_loader:
                view1 = view1.to(self.device, non_blocking=True)
                view2 = view2.to(self.device, non_blocking=True)

                self.optimizer.zero_grad(set_to_none=True)

                z1 = self.model(view1)
                z2 = self.model(view2)

                loss = self.criterion(z1, z2)

                loss.backward()
                self.optimizer.step()

                running_loss += loss.item()

            avg_loss = running_loss / len(self.ssl_loader)

            print(
                f"SSL Epoch [{epoch + 1}/{self.num_epochs}] "
                f"Loss: {avg_loss:.4f}"
            )

        torch.save(self.model.encoder.state_dict(), self.save_path)
        print(f"Αποθηκεύτηκε ο pretrained encoder στο: {os.path.abspath(self.save_path)}")

        return self.model.encoder

#----------------------------------------------------------------------------------

#End of section for the encoder and SSL model
#==================================================================================

class ModelTester:
    """Αξιολόγηση του εκπαιδευμένου μοντέλου στο test set + οπτικά παραδείγματα."""

    def __init__(self, model, test_loader, test_dataset, save_path, device=None):
        self.model = model
        self.test_loader = test_loader
        self.test_dataset = test_dataset
        self.save_path = save_path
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

    def _save_confusion_matrix(self, cm, save_path=None):
        if save_path is None:
            save_path = self.save_path + "/confusion_matrix.png"
        else: save_path = os.path.join(save_path, "confusion_matrix.png")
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
    def show_examples(self, n=8, save_path=None):
        if save_path is None:
            save_path = self.save_path + "/prediction_examples.png"
        else: 
            save_path = os.path.join(save_path, "prediction_examples.png")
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

            ax.imshow(self.denormalize(image))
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

    @staticmethod
    def denormalize(tensor):
        """Αναιρεί την κανονικοποίηση ImageNet ώστε η εικόνα να είναι εμφανίσιμη."""
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        img = tensor.cpu() * std + mean
        return img.clamp(0, 1).permute(1, 2, 0).numpy()
