import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Απλό Fully Connected μοντέλο (για MNIST)
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.linear = nn.Linear(28*28, 10)

    def forward(self, x):
        x = x.view(-1, 28*28)
        return self.linear(x)

# Προετοιμασία δεδομένων
transform = transforms.ToTensor()
train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

# Αρχικοποίηση μοντέλου, συνάρτησης κόστους και learning rate
model = SimpleModel()
criterion = nn.CrossEntropyLoss()
learning_rate = 0.01
num_epochs = 20

# Επαναληπτική διαδικασία SGD
for epoch in range(num_epochs):
    epoch_loss = 0.0
    for images, labels in train_loader:
        # Βήμα (1): Reset gradients
        model.zero_grad()

        # Βήμα (2): Forward pass
        outputs = model(images)

        # Βήμα (3): Υπολογισμός κόστους και gradient
        loss = criterion(outputs, labels)
        loss.backward()

        # Βήμα (4): Χειροκίνητο SGD update
        with torch.no_grad():
            for param in model.parameters():
                param -= learning_rate * param.grad

        epoch_loss += loss.item()

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss/len(train_loader):.4f}")
