"""
Extract the tar.gz CSV files from DDL judicial data.
We use CSV format (smaller than DTA).
"""
import tarfile
import os

base_dir = r'c:\Users\yashr\OneDrive\Desktop\DS-CP\data\raw\csv'

tar_files = [
    os.path.join(base_dir, 'cases', 'cases.tar.gz'),
    os.path.join(base_dir, 'keys', 'keys.tar.gz'),
    os.path.join(base_dir, 'judges_clean.tar.gz'),
    os.path.join(base_dir, 'acts_sections.tar.gz'),
]

for tar_path in tar_files:
    if os.path.exists(tar_path):
        extract_dir = os.path.dirname(tar_path)
        print(f"\nExtracting: {os.path.basename(tar_path)}")
        print(f"  From: {tar_path}")
        print(f"  To:   {extract_dir}")
        
        with tarfile.open(tar_path, 'r:gz') as tar:
            # List contents first
            members = tar.getnames()
            total_size = sum(m.size for m in tar.getmembers() if m.isfile()) / (1024*1024)
            print(f"  Contains {len(members)} entries, ~{total_size:.0f} MB uncompressed")
            for m in sorted(members)[:20]:
                print(f"    {m}")
            if len(members) > 20:
                print(f"    ... and {len(members)-20} more")
            
            # Extract
            tar.extractall(extract_dir)
        print(f"  Done!")
    else:
        print(f"NOT FOUND: {tar_path}")

# Show final structure
print("\n\n=== Final CSV data structure ===")
for root, dirs, files in os.walk(base_dir):
    depth = root.replace(base_dir, '').count(os.sep)
    indent = '  ' * depth
    folder_name = os.path.basename(root)
    print(f"{indent}{folder_name}/")
    sub_indent = '  ' * (depth + 1)
    for f in sorted(files):
        if f.endswith('.tar.gz'):
            continue
        fpath = os.path.join(root, f)
        size_mb = os.path.getsize(fpath) / (1024 * 1024)
        print(f"{sub_indent}{f} ({size_mb:.1f} MB)")

