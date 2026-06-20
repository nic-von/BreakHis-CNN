import torch
import CNNs as cnn

def train_model(data_manager):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    deep_model = cnn.CustomDeepCNN()
    deep_model = deep_model.to(device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(deep_model.parameters(), lr=0.0001)

    num_epochs = 20

    # Παίρνουμε τον loader από το instance που περάσαμε
    train_loader = data_manager.train_loader

    for epoch in range(num_epochs):
        deep_model.train() 
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = deep_model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = 100.0 * correct / total

        print(f"Epoch [{epoch+1}/{num_epochs}] - Loss: {epoch_loss:.4f} - Accuracy: {epoch_acc:.2f}%")