from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Ορισμός μετασχηματισμού για μετατροπή των εικόνων σε tensors
transform = transforms.ToTensor()

# Φόρτωση του MNIST training set
train_data = datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

# Ορισμός μεγέθους mini-batch
batch_size = 64 

# Χωρισμός σε mini-batches με χρήση DataLoader
train_loader = DataLoader(
    dataset=train_data,
    batch_size=batch_size,
    shuffle=True  # shuffle=True για ανακάτεμα των δεδομένων ανά εποχή
)

# Παράδειγμα: εμφάνιση μεγέθους κάθε mini-batch
for i, (images, labels) in enumerate(train_loader):
    print(f"Mini-batch {i+1}:")
    print(f"  Εικόνες shape: {images.shape}")  # [batch_size, 1, 28, 28]
    print(f"  Ετικέτες shape: {labels.shape}") # [batch_size]
    break  # αφαίρεσέ το αν θέλεις να δεις όλα τα batches
