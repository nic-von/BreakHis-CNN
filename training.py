import os
import torch
import torch.nn as nn
import torch.optim as optim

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