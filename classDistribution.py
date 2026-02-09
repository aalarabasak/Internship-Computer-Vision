import os
from collections import Counter

labels_dir = '/home/abasak/Desktop/v016/train'

# List to hold the class labels
class_counts = []

# Read all the label files
for label_file in os.listdir(labels_dir):
    if label_file.endswith('.txt'):
        with open(os.path.join(labels_dir, label_file)) as f:
            for line in f:
                class_id = int(line.split()[0])  # The class ID at the beginning of each line
                class_counts.append(class_id)

# Count the number of examples per class
class_distribution = Counter(class_counts)

print("Class Distribution:")
for class_id, count in class_distribution.items():
    print(f"Class {class_id}: {count} examples")
