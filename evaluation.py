import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score, f1_score


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


test_dataset = datasets.ImageFolder("dataset_split/test",transform=transform)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False)


model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(test_dataset.classes))
model.load_state_dict(torch.load("model.pth", map_location=device))
model = model.to(device)
model.eval()


y_true, y_pred = [], []

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)

        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())


print("Classification Report")
print(classification_report(y_true, y_pred, target_names=test_dataset.classes))

print("Balanced Accuracy:", balanced_accuracy_score(y_true, y_pred))
print("F1-score (macro):", f1_score(y_true, y_pred, average="macro"))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))
