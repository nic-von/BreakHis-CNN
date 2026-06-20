import torch
import CNNs as cnn
import dataManager as dm

# Επιλογή συσκευής (GPU αν είναι διαθέσιμη, αλλιώς CPU)
def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    deep_model = cnn.CustomDeepCNN()
    deep_model = deep_model.to(device)

    # Ορισμός συνάρτησης κόστους και βελτιστοποιητή
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(deep_model.parameters(), lr=0.0001)

    # ΟΡΙΣΜΟΣ ΤΩΝ EPOCHS
    num_epochs = 20

    # Training Loop
    for epoch in range(num_epochs):
        deep_model.train() # Θέτει το μοντέλο σε training mode
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in dm.train_loader:
            images, labels = images.to(device), labels.to(device)

            # Μηδενισμός των gradients
            optimizer.zero_grad()

            # Forward pass (Πρόβλεψη)
            outputs = deep_model(images)
            loss = criterion(outputs, labels)

            # Backward pass και βελτιστοποίηση (Εκπαίδευση)
            loss.backward()
            optimizer.step()

            # Υπολογισμός στατιστικών
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / len(dm.train_loader.dataset)
        epoch_acc = 100.0 * correct / total

        print(f"Epoch [{epoch+1}/{num_epochs}] - Loss: {epoch_loss:.4f} - Accuracy: {epoch_acc:.2f}%")