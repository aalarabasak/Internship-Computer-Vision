import os
import cv2

# List of class IDs to upsample
class_ids_to_upsample = {9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}

def crop_and_recalculate_bbox(image_path, label_path, output_image_dir, output_label_dir, crop_size=(640, 640)):
    # Load the image
    image = cv2.imread(image_path)
    img_height, img_width = image.shape[:2]

    # Load the annotation file
    with open(label_path, 'r') as file:
        lines = file.readlines()

    # Initialize variables to find the best crop position
    x_start, y_start = None, None

    # First pass: Find a crop region based on the target class IDs
    for line in lines:
        class_id, x_center, y_center, bbox_width, bbox_height = map(float, line.split())

        if int(class_id) in class_ids_to_upsample:
            # Convert normalized values to absolute pixel values
            x_center_pixel = int(x_center * img_width)
            y_center_pixel = int(y_center * img_height)

            # Calculate the top-left corner of the crop
            x_start = max(0, x_center_pixel - crop_size[0] // 2)
            y_start = max(0, y_center_pixel - crop_size[1] // 2)

            # Ensure the crop does not exceed the image boundaries
            if x_start + crop_size[0] > img_width:
                x_start = img_width - crop_size[0]
            if y_start + crop_size[1] > img_height:
                y_start = img_height - crop_size[1]
           
            # Debug statement
            print(f"Cropping {os.path.basename(image_path)} at x_start={x_start}, y_start={y_start}")

            break  # Stop after finding the first valid crop

    # If no valid crop was found based on the target class IDs, skip this image
    if x_start is None or y_start is None:
        return

    # Crop the image
    cropped_image = image[y_start:y_start + crop_size[1], x_start:x_start + crop_size[0]]

    # Second pass: Recalculate and save bounding boxes for all classes in the cropped region
    output_annotations = []
    for line in lines:
        class_id, x_center, y_center, bbox_width, bbox_height = map(float, line.split())

        # Convert normalized values to absolute pixel values
        x_center_pixel = int(x_center * img_width)
        y_center_pixel = int(y_center * img_height)
        bbox_width_pixel = int(bbox_width * img_width)
        bbox_height_pixel = int(bbox_height * img_height)

        # Check if the bounding box is within the crop region
        if (x_start <= x_center_pixel <= x_start + crop_size[0]) and (y_start <= y_center_pixel <= y_start + crop_size[1]):
            # Recalculate the bounding box coordinates relative to the cropped image
            new_x_center = (x_center_pixel - x_start) / crop_size[0]
            new_y_center = (y_center_pixel - y_start) / crop_size[1]
            new_bbox_width = bbox_width_pixel / crop_size[0]
            new_bbox_height = bbox_height_pixel / crop_size[1]

            output_annotations.append(f"{int(class_id)} {new_x_center:.6f} {new_y_center:.6f} {new_bbox_width:.6f} {new_bbox_height:.6f}\n")

    # If there are valid bounding boxes, save the cropped image and new annotations
    if output_annotations:
        # Save the cropped image with a new filename indicating upsampling
        base_filename = os.path.splitext(os.path.basename(image_path))[0]
        output_image_path = os.path.join(output_image_dir, f"{base_filename}_upsampled.png")
        cv2.imwrite(output_image_path, cropped_image)

        # Save the new annotation in YOLO format (normalized values) with updated filename
        output_label_path = os.path.join(output_label_dir, f"{base_filename}_upsampled.txt")
        with open(output_label_path, 'w') as out_file:
            out_file.writelines(output_annotations)

def process_dataset(images_dir, labels_dir, output_images_dir, output_labels_dir):
    os.makedirs(output_images_dir, exist_ok=True)
    os.makedirs(output_labels_dir, exist_ok=True)

    for filename in os.listdir(images_dir):
        if filename.endswith('.png'):  # Adjust the file extension as necessary
            image_path = os.path.join(images_dir, filename)
            label_path = os.path.join(labels_dir, filename.replace('.png', '.txt'))

            crop_and_recalculate_bbox(image_path, label_path, output_images_dir, output_labels_dir)

images_dir = '/home/abasak/Desktop/v016/train'
labels_dir = '/home/abasak/Desktop/v016/train'
output_images_dir = '/home/abasak/Desktop/improved_upsampledData'
output_labels_dir = '/home/abasak/Desktop/improved_upsampledData'

# Process the dataset
process_dataset(images_dir, labels_dir, output_images_dir, output_labels_dir)
print("finished!!")
