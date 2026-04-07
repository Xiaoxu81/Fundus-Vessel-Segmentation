import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader
import numpy as np

from classify import SimpleClassifier, train_dataset, evaluate_model  # Assuming evaluate_model function is available
import matplotlib.pyplot as plt

# Define model
input_size = 3 * 256 * 256
num_classes = len(train_dataset.classes)
model = SimpleClassifier(input_size, num_classes)

# Define loss function and optimizer
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

# Record loss values
loss_values = []
accuracy_values = []
iou_values = []
recall_values = []

# Load training DataLoader
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# If your model is on GPU, make sure to move it to GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Training and recording loss and metrics
epochs = 50
for epoch in range(epochs):
    running_loss = 0.0
    epoch_accuracy = 0.0
    epoch_iou = 0.0
    epoch_recall = 0.0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

        # Evaluation metrics
        accuracy, iou, recall = evaluate_model(model, inputs,
                                               labels)  # Implement this function according to your requirements
        epoch_accuracy += accuracy
        epoch_iou += iou
        epoch_recall += recall

    # Calculate average metrics
    epoch_loss = running_loss / len(train_loader)
    epoch_accuracy /= len(train_loader)
    epoch_iou /= len(train_loader)
    epoch_recall /= len(train_loader)

    # Record metrics
    loss_values.append(epoch_loss)
    accuracy_values.append(epoch_accuracy)
    iou_values.append(epoch_iou)
    recall_values.append(epoch_recall)

    print(
        f"Epoch [{epoch + 1}/{epochs}], Loss: {epoch_loss}, Accuracy: {epoch_accuracy}, IoU: {epoch_iou}, Recall: {epoch_recall}")

# Plot loss and metrics
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(range(1, epochs + 1), loss_values, marker='o')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Over Epochs')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(range(1, epochs + 1), accuracy_values, marker='o', label='Accuracy')
plt.plot(range(1, epochs + 1), iou_values, marker='o', label='IoU')
plt.plot(range(1, epochs + 1), recall_values, marker='o', label='Recall')
plt.xlabel('Epoch')
plt.ylabel('Metrics')
plt.title('Training Metrics Over Epochs')
plt.legend()
plt.grid(True)

plt.show()

# Save model
model_save_path = "D:/My_Documents/eye_recognition/preprocessed_eye_diseases_fundus_images/path_to_save_model.pth"
torch.save(model.state_dict(), model_save_path)
print("模型已保存至:", model_save_path)
