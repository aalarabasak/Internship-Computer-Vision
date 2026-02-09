import cv2
import os

# Function to draw bounding boxes on the image
def draw_bounding_boxes(image_path, annotation_path, output_path):
    # Load the image
    image = cv2.imread(image_path)

    # Read the annotation file
    with open(annotation_path, 'r') as file:
        lines = file.readlines()

    # Image dimensions
    img_height, img_width, _ = image.shape

    # Parse each line in the annotation file
    for line in lines:
        # YOLO format: class_id, x_center, y_center, width, height
        class_id, x_center, y_center, width, height = map(float, line.split())

        # Convert YOLO format to bounding box coordinates
        x_center *= img_width
        y_center *= img_height
        width *= img_width
        height *= img_height

        # Calculate top-left and bottom-right corners of the bounding box
        x1 = int(x_center - width / 2)
        y1 = int(y_center - height / 2)
        x2 = int(x_center + width / 2)
        y2 = int(y_center + height / 2)

        # Draw the bounding box on the image
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Optionally, add the class ID on the image
        cv2.putText(image, str(int(class_id)), (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Save the image with bounding boxes to the output path
    cv2.imwrite(output_path, image)

images_folder = '/home/abasak/Desktop/improved_upsampledData'  
annotations_folder = '/home/abasak/Desktop/improved_upsampledData'  # YOLO annotations
output_folder = '/home/abasak/Desktop/check_boundingboxes3'  

# Ensure the output folder exists
os.makedirs(output_folder, exist_ok=True)

# Loop through all images and annotations
for filename in os.listdir(images_folder):
    if filename.endswith('.png') or filename.endswith('.jpg'):  
        image_path = os.path.join(images_folder, filename)
        annotation_path = os.path.join(annotations_folder, filename.replace('.png', '.txt').replace('.jpg', '.txt'))
        
        # Define the output path 
        output_path = os.path.join(output_folder, filename)
        
        # Draw the bounding boxes and save the new image
        draw_bounding_boxes(image_path, annotation_path, output_path)

print("Bounding boxes drawn and images saved successfully.")
