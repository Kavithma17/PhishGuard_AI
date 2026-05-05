import pandas as pd
import re
import os

def prepare_data(sql_path, html_folder, output_path='data/master_metadata.csv'):
    # 1. Parse the SQL file to get URL, Filename, and Label
    print("Reading SQL index...")
    data = []
    # Pattern to match: (id, 'url', 'filename.html', label, 'date')
    pattern = re.compile(r"\(\d+,\s*'(.*?)',\s*'(.*?)',\s*(\d),\s*'.*?'\)")

    with open(sql_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            matches = pattern.findall(line)
            for m in matches:
                data.append({
                    'url': m[0],
                    'html_file': m[1],
                    'label': int(m[2])
                })

    full_df = pd.DataFrame(data)
    
    # 2. Alignment Check: Keep only the files you actually downloaded in Part 1
    print("Aligning with downloaded HTML files...")
    existing_files = set(os.listdir(html_folder))
    
    # We only keep rows where the html_file exists in your folder
    filtered_df = full_df[full_df['html_file'].isin(existing_files)].copy()
    
    # Add the full path for easier loading later
    filtered_df['file_path'] = filtered_df['html_file'].apply(lambda x: os.path.join(html_folder, x))

    # 3. Save the result
    filtered_df.to_csv(output_path, index=False)
    print(f"Done! Created metadata for {len(filtered_df)} samples.")
    print(filtered_df.head())

if __name__ == "__main__":
    # Update 'data/dataset' to the actual folder name where your .html files are
    prepare_data('data/index.sql', 'data/dataset/')