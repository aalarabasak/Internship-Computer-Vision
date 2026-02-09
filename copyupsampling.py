import shutil
import os

source_dir = '/home/abasak/Desktop/improved_upsampledData'
destination_dir = '/home/abasak/Desktop/v016/train'


# Get the list of files in the source directory
files = os.listdir(source_dir)

# Filter files by extension (e.g., '.png' for images, '.txt' for text files)
files_to_copy = [file for file in files if file.endswith(('.png', '.txt'))]

# Copy each file to the destination directory
for file_name in files_to_copy:
    full_file_name = os.path.join(source_dir, file_name)
    if os.path.isfile(full_file_name):
        shutil.copy(full_file_name, destination_dir)

print(f"Copied {len(files_to_copy)} files to {destination_dir}")

