"""
Extract DDL Judicial Data zip and explore contents.
"""
import zipfile
import os

zip_path = r'c:\Users\yashr\OneDrive\Desktop\DS-CP\data\raw\ddl_judicial_data.zip'
extract_dir = r'c:\Users\yashr\OneDrive\Desktop\DS-CP\data\raw'

print("Listing zip contents...")
with zipfile.ZipFile(zip_path, 'r') as z:
    file_list = z.namelist()
    print(f"Total entries: {len(file_list)}")
    
    # Show all files with sizes
    for f in sorted(file_list):
        info = z.getinfo(f)
        size_mb = info.file_size / (1024 * 1024)
        if size_mb > 0.01:  # Only show files > 10KB
            print(f"  {size_mb:>10.1f} MB  {f}")

print(f"\nExtracting to: {extract_dir}")
print("This may take several minutes for 4.8 GB...")

with zipfile.ZipFile(zip_path, 'r') as z:
    z.extractall(extract_dir)

print("Extraction complete!")

# Show what we got
for root, dirs, files in os.walk(extract_dir):
    # Skip the zip file itself
    depth = root.replace(extract_dir, '').count(os.sep)
    indent = '  ' * depth
    folder_name = os.path.basename(root)
    print(f"{indent}{folder_name}/")
    sub_indent = '  ' * (depth + 1)
    for f in sorted(files):
        if f.endswith('.zip'):
            continue
        fpath = os.path.join(root, f)
        size_mb = os.path.getsize(fpath) / (1024 * 1024)
        print(f"{sub_indent}{f} ({size_mb:.1f} MB)")

