import matplotlib.pyplot as plt
from torchvision import datasets, transforms

# Ορισμός μετασχηματισμού (μετατροπή σε Tensor)
transform = transforms.ToTensor()

# Φόρτωση των δεδομένων (training και testing)
train_data = datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

test_data = datasets.MNIST(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

# Επιλογή ενός δείγματος από κάθε κλάση (0 έως 9)
examples = {}
for img, label in train_data:
    if label not in examples:
        examples[label] = img
    if len(examples) == 10:
        break

# Εμφάνιση των εικόνων
fig, axes = plt.subplots(1, 10, figsize=(15, 2))
for i in range(10):
    axes[i].imshow(examples[i].squeeze(), cmap='gray')
    axes[i].set_title(f"Label: {i}")
    axes[i].axis('off')

plt.suptitle("Μία εικόνα από κάθε κλάση του MNIST (Training Set)")
plt.tight_layout()
plt.show()
