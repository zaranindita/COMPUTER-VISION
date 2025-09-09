import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Testing on: {device}")


test_dir = "dataset_split/test"


transform = transforms.Compose([
    transforms.Resize((224, 224)), 
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


test_dataset = datasets.ImageFolder(test_dir, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# load model
model = models.resnet18(weights=None) 
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)
model.load_state_dict(torch.load("fall_detection_resnet18.pth", map_location=device))
model = model.to(device)
model.eval()

# evaluasi
correct, total = 0, 0
class_correct = [0 for _ in range(2)]
class_total = [0 for _ in range(2)]

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, predicted = outputs.max(1)

        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        
        for i in range(len(labels)):
            label = labels[i]
            class_correct[label] += (predicted[i] == label).item()
            class_total[label] += 1
print(f"Test Accuracy: {100 * correct / total:.2f}%")

# akurasi per kelas
classes = test_dataset.classes
for i, classname in enumerate(classes):
    if class_total[i] > 0:
        acc = 100 * class_correct[i] / class_total[i]
        print(f"Accuracy for class {classname}: {acc:.2f}% ({class_correct[i]}/{class_total[i]})")
    else:
        print(f"No samples for class {classname}")
