import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Δεδομένα
transform = transforms.ToTensor()
train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

# Απλό μοντέλο (ή βάλε CNN)
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.linear = nn.Linear(28*28, 10)

    def forward(self, x):
        x = x.view(-1, 28*28)
        return self.linear(x)

model = SimpleModel()

# Συνάρτηση κόστους
criterion = nn.CrossEntropyLoss()

# Learning rate (μ)
learning_rate = 0.01

# Πάρε ένα mini-batch
images, labels = next(iter(train_loader))

# Βήμα 1: Μηδενισμός gradients
model.zero_grad()

# Βήμα 2: Forward pass
outputs = model(images)

# Βήμα 3: Υπολογισμός κόστους και gradient
loss = criterion(outputs, labels)
loss.backward()

# Βήμα 4: Ενημέρωση παραμέτρων W με το χέρι (SGD rule)
with torch.no_grad():
    for param in model.parameters():
        param -= learning_rate * param.grad
