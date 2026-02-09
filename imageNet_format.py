import os
import shutil

train_folder = '/home/abasak/Desktop/v016/train'
val_folder = '/home/abasak/Desktop/v016/val'

def organize_images(folder):
    for txt_file in os.listdir(folder):
        if txt_file.endswith('.txt'):
            # Get the base name of the file (without extension)
            base_name = os.path.splitext(txt_file)[0]
            
            # Define the corresponding image file with .png extension
            image_file = base_name + '.png'
            
            # Check if the image file exists
            if not os.path.exists(os.path.join(folder, image_file)):
                print(f"Warning: No image file found for {txt_file}")
                continue
            
            # Read the class ID from the txt file
            with open(os.path.join(folder, txt_file), 'r') as f:
                class_id = f.readline().split()[0]
            
            # Create a folder for the class if it doesn't exist
            class_folder = os.path.join(folder, class_id)
            if not os.path.exists(class_folder):
                os.makedirs(class_folder)
            
            # Move the image to the class folder
            shutil.move(os.path.join(folder, image_file), os.path.join(class_folder, image_file))
            
            # Optionally, move the txt file as well
            shutil.move(os.path.join(folder, txt_file), os.path.join(class_folder, txt_file))

# Organize both the train and val folders
organize_images(train_folder)
organize_images(val_folder)

print("Dataset has been successfully converted to ImageNet format.")
