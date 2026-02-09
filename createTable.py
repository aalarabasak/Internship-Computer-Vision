import pandas as pd

# Reading the text file and converting it into a DataFrame
file_path = '/home/abasak/Desktop/output.txt'

# Reading the file with tab-separated values
df = pd.read_csv(file_path, sep='\t')

# Saving the DataFrame to a CSV file
csv_file_path = '/home/abasak/Desktop/upsampledVALresults.csv'
df.to_csv(csv_file_path, index=False)

csv_file_path
