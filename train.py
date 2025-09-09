import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from collections import Counter


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# datset
train_dataset = datasets.ImageFolder("dataset_split/train",transform=transform)
val_dataset = datasets.ImageFolder("dataset_split/val",transform=transform)


targets = [label for _, label in train_dataset.samples]
class_counts = Counter(targets)
num_samples = sum(class_counts.values())
class_weights = [num_samples / class_counts[i] for i in range(len(class_counts))]
class_weights_tensor = torch.FloatTensor(class_weights).to(device)

# weighted sampler biar seimbang
sample_weights = [class_weights[label] for _, label in train_dataset.samples]
sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)


train_loader = DataLoader(train_dataset, batch_size=32, sampler=sampler)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# model
model = models.resnet18(weights=None)  # bisa diganti pretrained
model.fc = nn.Linear(model.fc.in_features, len(train_dataset.classes))
model = model.to(device)


criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# train
for epoch in range(10):
    model.train()
    running_loss = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch [{epoch+1}/10], Loss: {running_loss/len(train_loader):.4f}")


torch.save(model.state_dict(), "model2.pth")


