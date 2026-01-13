import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
import numpy as np

# CNN Αρχιτεκτονική σύμφωνα με την Εικόνα
class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=3, stride=1, padding=0)  # 6 x 26 x 26 1ο Convolutional Block
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)               #  6 x 13 x 13 

        self.conv2 = nn.Conv2d(6, 16, kernel_size=3, stride=1, padding=0) # 16 x 11 x 11 2ο Convolutional Block
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)                # 16 x 5 x 5

        self.fc1 = nn.Linear(16 * 5 * 5, 120) # Fully Connected Layers
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)  # Χωρίς Softmax γιατί το CrossEntropyLoss το περιλαμβάνει

# Φόρτωση MNIST Δεδομένων 
transform = transforms.ToTensor()
train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_data = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=1000, shuffle=False)

# ΕΡΩΤΗΜΑ 2- Εκπαίδευση με τον αλγόριθμο SGD
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNNModel().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01) # Ο αλγόριθμος SGD 
num_epochs = 10

train_losses = []
test_losses = []
test_accuracies = []

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad() # βήμα 1: μηδενισμός gradients
        outputs = model(images) # βήμα 2: forward pass
        loss = criterion(outputs, labels) # βήμα 3: υπολογισμός loss
        loss.backward() # βήμα 4: υπολογισμός gradient (backward pass)
        optimizer.step()  # βήμα 5: ενημέρωση βαρών με βάση το gradient
        running_loss += loss.item()

    avg_train_loss = running_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    # ΕΡΩΤΗΜΑ 3 - Αξιολόγηση στο Test Set 
    model.eval()
    correct = 0
    total = 0
    test_loss = 0.0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    avg_test_loss = test_loss / len(test_loader)
    accuracy = correct / total
    test_losses.append(avg_test_loss)
    test_accuracies.append(accuracy)

    print(f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {avg_train_loss:.4f} | Test Loss: {avg_test_loss:.4f} | Accuracy: {accuracy*100:.2f}%")

# Γράφημα Loss & Accuracy 
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(range(1, num_epochs+1), train_losses, label='Train Loss')
plt.plot(range(1, num_epochs+1), test_losses, label='Test Loss')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("CNN Loss ανά Epoch")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(range(1, num_epochs+1), [a*100 for a in test_accuracies], label='Test Accuracy', color='green')
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("CNN Accuracy στο Test Set")
plt.legend()

plt.tight_layout()
plt.show()

# 5. ΕΡΩΤΗΜΑ 4 - Confusion Matrix 
all_preds = []
all_labels = []

model.eval()
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())

cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(10), yticklabels=range(10))
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('CNN Confusion Matrix στο Test Set')
plt.show()
