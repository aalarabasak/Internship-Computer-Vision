import torch
from models.yolo import Model

# Load the model architecture (only necessary if you want to redefine the model structure)
model = Model('models/yolov3.yaml')  #  YOLOv3 model definition file

# Load the checkpoint
checkpoint = torch.load('runs/train/yolov3-custom6/weights/best.pt', map_location='cpu')

# Since 'model' is already a fully initialized model, we can use it directly
model = checkpoint['model']

# Print Model Layers and Weights
print("Model Layers and Weights:")
for name, param in model.named_parameters():
    print(f"Layer: {name} | Size: {param.size()}")
    print(param)

#Print Additional Checkpoint Information
print("\nAdditional Checkpoint Information:")
print(f"Checkpoint keys: {checkpoint.keys()}")
print(f"Epoch: {checkpoint['epoch']}")
print(f"Best fitness: {checkpoint['best_fitness']}")