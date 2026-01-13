import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Προετοιμασία δεδομένων
transform = transforms.ToTensor()
train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

# Απλό μοντέλο για το παράδειγμα (ή βάλε το CNN που φτιάξαμε πριν)
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.linear = nn.Linear(28*28, 10)

    def forward(self, x):
        x = x.view(-1, 28*28)  # Flatten
        return self.linear(x)

# Αρχικοποίηση μοντέλου και loss
model = SimpleModel()
criterion = nn.CrossEntropyLoss()

# Λήψη ενός mini-batch
images, labels = next(iter(train_loader))

# Zero gradients από προηγούμενο βήμα
model.zero_grad()

# Forward pass
outputs = model(images)

# Υπολογισμός της στοχαστικής συνάρτησης κόστους
loss = criterion(outputs, labels)

# Backward pass – υπολογισμός gradient (∇̂F)
loss.backward()

# Εμφάνιση μέσου απόλυτου gradient από ένα βάρος
for name, param in model.named_parameters():
    if param.grad is not None:
        print(f"{name} -> Gradient mean: {param.grad.abs().mean().item():.6f}")
