import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader
yuce
from classify import SimpleClassifier, train_dataset  # 导入SimpleClassifier类和train_dataset
import matplotlib.pyplot as plt

# 加载模型
model_path = "D:/My_Documents/eye_recognition/preprocessed_eye_diseases_fundus_images/path_to_save_model.pth"
checkpoint = torch.load(model_path)
state_dict = checkpoint

input_size = 3 * 256 * 256
num_classes = len(train_dataset.classes)

model = SimpleClassifier(input_size, num_classes)
model.eval()
model.load_state_dict(state_dict)

# 定义类别名称字典
class_names = {
    0: "cataract",
    1: "diabetic_retinopathy",
    2: "glaucoma",
    3: "normal"
}

# 定义损失函数和优化器
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

# 记录损失值的列表
loss_values = []

# 定义预处理转换
preprocess = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 加载要分类的图像
image_path = "D:\My_Documents\eye_recognition\preprocessed_eye_diseases_fundus_images\seg_dataset\glaucoma\_0_4517448.jpg"
image = Image.open(image_path)
image_tensor = preprocess(image)
image_tensor = image_tensor.unsqueeze(0)  # 添加一个维度作为 batch

# 如果你的模型在GPU上，确保将图像和模型转移到GPU上
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
image_tensor = image_tensor.to(device)

# 进行图像分类
with torch.no_grad():
    outputs = model(image_tensor)
    _, predicted = torch.max(outputs, 1)
    predicted_class_id = predicted.item()
    predicted_class_name = class_names[predicted_class_id]

    print("Predicted class:", predicted_class_name)
