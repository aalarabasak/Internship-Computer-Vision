import streamlit as st
from PIL import Image
import numpy as np
import torch
import cv2
from pathlib import Path
import sys


# Set the path to the YOLOv3 directory
yolov3_path = Path("/home/abasak/Documents/yolov3")  
sys.path.append(str(yolov3_path))


# Import necessary functions from the YOLOv3 repository
from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_boxes
from utils.torch_utils import select_device


# Function to load the YOLOv3 model
def load_model(weights_path, device):
   model = attempt_load(weights_path)
   model.to(device)
   model.eval()  # Set model to evaluation mode
   return model


# Function to preserve aspect ratio during resizing
def letterbox(image, new_shape=(416, 416), color=(114, 114, 114)):
   shape = image.shape[:2]
   if isinstance(new_shape, int):
       new_shape = (new_shape, new_shape)
  
   r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
   new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
   dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
   dw /= 2  # divide padding into 2 sides
   dh /= 2
  
   image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
   top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
   left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
   image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
   return image, r, (dw, dh)


# Function to run inference on an image
def detect_image(model, image, device):
   # Convert image to BGR format (OpenCV format)
   image_np = np.array(image)
   image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
  
   # Resize image while preserving aspect ratio
   image_bgr, ratio, (dw, dh) = letterbox(image_bgr, new_shape=(416, 416))
  
   # Preprocess image and run inference
   img = image_bgr.transpose(2, 0, 1)  # Rearrange the dimensions for PyTorch
   img = np.expand_dims(img, axis=0)  # Add a batch dimension
   img = np.ascontiguousarray(img)


   img = torch.from_numpy(img).to(device).float() / 255.0  # Normalize and move to device


   with torch.no_grad():
       pred = model(img, augment=False)[0]
       pred = non_max_suppression(pred, 0.1, 0.45, classes=None, agnostic=False)
  
   return pred, ratio, dw, dh


# Function to draw bounding boxes on the image
def draw_boxes(image, detections, ratio, dw, dh):
   if detections is not None and len(detections):
       detections[:, :4] = scale_boxes((416, 416), detections[:, :4], image.shape).round()
       for *xyxy, conf, cls in detections:
           label = f'{int(cls)} {conf:.2f}'  # Class ID and confidence
           font_scale = 1.4  # Increase this value to make the text larger
           thickness = 2 # Increase this value to make the text bolder
           cv2.putText(image, label, (int(xyxy[0]), int(xyxy[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thickness)
           cv2.rectangle(image, (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3])), (0, 255, 0), 2)
   return image


# Streamlit App
st.title("Traffic Sign Detection with YOLOv3")


# Upload Image
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])


if uploaded_file is not None:
   # Convert the uploaded file to an image
   image = Image.open(uploaded_file)
   st.image(image, caption='Uploaded Image.', use_column_width=True)
   st.write("")


   # Load YOLOv3 model
   model_path = 'runs/train/yolov3-last2/weights/best.pt'  
   device = select_device('0' if torch.cuda.is_available() else 'cpu')  # Use GPU if available
   model = load_model(model_path, device)
  
   st.write("Detecting traffic signs...")


   # Run detection
   detections, ratio, dw, dh = detect_image(model, image, device)
  
   # Draw bounding boxes
   image_np = np.array(image)
   image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
   detected_image = draw_boxes(image_bgr, detections[0], ratio, dw, dh)
  
   # Convert back to RGB for display
   detected_image_rgb = cv2.cvtColor(detected_image, cv2.COLOR_BGR2RGB)
   st.image(detected_image_rgb, caption='Detected Traffic Signs', use_column_width=True)



