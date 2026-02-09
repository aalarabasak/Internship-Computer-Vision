import os
import pandas as pd
from collections import Counter
import yaml

# Load the CSV file
csv_path = '/home/abasak/Desktop/upsampledVALresults.csv'
df = pd.read_csv(csv_path)

# Path to the v016 dataset's training labels directory
train_labels_dir = '/home/abasak/Desktop/eskiv016/train'  

# Path to the dataset YAML file (where the class names and IDs are stored)
yaml_path = '/home/abasak/Desktop/eskiv016/data.yaml'  

# Load the class names from the YAML file
with open(yaml_path, 'r') as file:
    data = yaml.safe_load(file)
    class_names = data['names']

# Create a mapping from class names to class IDs
name_to_id = {name: idx for idx, name in enumerate(class_names)}

# Initialize a counter for instances
instance_counter = Counter()

# Count the instances in the training set
for label_file in os.listdir(train_labels_dir):
    if label_file.endswith('.txt'):  # Only process .txt files
        with open(os.path.join(train_labels_dir, label_file), 'r') as file:
            for line in file:
                class_id = int(line.split()[0])  # Get the class ID from the line
                instance_counter[class_id] += 1

# Replace the values in the 'Instances' column with the training set counts
for index, row in df.iterrows():
    class_name = row['Class Name']  # Use the correct column name 'Class'
    class_id = name_to_id.get(class_name, None)
    if class_id is not None:
        df.at[index, 'Standard Instances'] = instance_counter.get(class_id, 0)  # Update the 'Standard Instances' column

# Replace 'Instances' column with 'Standard Instances' values
df['Standard Instances'] = df['Standard Instances'].fillna(0).astype(int)  # Fill NaN values with 0 and convert to integers
df['Instances'] = df['Standard Instances']

# Remove the 'Standard Instances' column
df = df.drop(columns=['Standard Instances'])

# Calculate the total number of instances and update the 'Overall (all)' row
total_instances = df['Instances'].sum()  # Sum of all instances
df.at[0, 'Instances'] = total_instances  # Update the first row (Overall (all))

# Save the updated CSV file
updated_csv_path = '/home/abasak/Desktop/updated_upsampledVALresults.csv'
df.to_csv(updated_csv_path, index=False)

# print the first few rows to verify
print(df.head())