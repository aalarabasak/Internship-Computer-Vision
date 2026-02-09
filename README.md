# Traffic Sign Detection Project

This repository contains scripts I developed during my internship. The project focuses on detecting traffic signs using YOLOv3, addressing class imbalance through custom upsampling algorithms, and deploying the model via a Streamlit web application.

Below is the explanation of the 9 scripts used in this project, covering data preprocessing, analysis, and deployment.

### 1. Deployment and Inference
* `app.py`: The main web interface built with Streamlit. It allows users to upload an image, runs the trained YOLOv3 model in the background, and displays the detected traffic signs with bounding boxes in real-time.

### 2. Data Engineering and Balancing (Upsampling)
* `improvedUpsampling.py`: A data augmentation script designed to solve class imbalance. Unlike standard cropping methods, this script detects all traffic signs within a cropped area (not just the target one) and recalculates their bounding boxes, ensuring no data loss during upsampling.
* `copyupsampling.py`: An automation script that merges the newly generated (upsampled) images into the main dataset directory, streamlining the data preparation process.
* `classDistribution.py`: Analyzes the dataset to count instances of each traffic sign class. It was essential for identifying underrepresented classes that needed upsampling.

### 3. Quality Assurance and Validation
* `verifyBoundBoxes.py`: A debugging tool used to verify the accuracy of the dataset. It draws bounding boxes on images based on label files, allowing visual confirmation that the upsampling and labeling processes were correct.
* `inspect_bestpt.py`: A utility to load and inspect the trained model weights (best.pt). It prints model layers and metrics to ensure the training checkpoint was saved correctly.

### 4. Reporting and Format Conversion
* `createTable.py`: Parses raw terminal outputs from training sessions and converts them into structured CSV files, making it easier to analyze precision/recall metrics.
* `updatecsvFile.py`: A correction script that validates the generated CSV reports. It cross-checks the instance counts with the training set and updates any discrepancies in the report.
* `imageNet_format.py`: A helper script that reorganizes the dataset directory structure from YOLO format to ImageNet format (class-based folders) for compatibility with different classification models.
