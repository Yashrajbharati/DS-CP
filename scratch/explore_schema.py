"""
Explore the DDL judicial data: column names, types, sample rows.
Start with the smallest year file for speed.
"""
import pandas as pd
import os

base = r'c:\Users\yashr\OneDrive\Desktop\DS-CP\data\raw\csv'

# 1. Cases file (smallest year: 2010, ~817 MB)
print("=" * 60)
print("CASES DATA (cases_2010.csv - first 5 rows)")
print("=" * 60)
cases_path = os.path.join(base, 'cases', 'cases_2010.csv')
df = pd.read_csv(cases_path, nrows=5, low_memory=False)
print(f"Columns ({len(df.columns)}):")
for col in df.columns:
    print(f"  {col}: {df[col].dtype} -> {df[col].iloc[0]}")

# Count rows in 2010
print(f"\nCounting rows in cases_2010...")
total = sum(1 for _ in open(cases_path, 'r', encoding='utf-8', errors='ignore')) - 1
print(f"  cases_2010.csv: {total:,} rows")

# 2. Key files
print("\n" + "=" * 60)
print("KEY FILES")
print("=" * 60)

key_files = ['type_name_key.csv', 'cases_state_key.csv', 'cases_district_key.csv',
             'cases_court_key.csv', 'disp_name_key.csv', 'purpose_name_key.csv']
for kf in key_files:
    kpath = os.path.join(base, 'keys', kf)
    if os.path.exists(kpath):
        kdf = pd.read_csv(kpath, nrows=5)
        print(f"\n{kf}: cols={list(kdf.columns)}")
        print(kdf.head(3).to_string(index=False))

# 3. Judges
print("\n" + "=" * 60)
print("JUDGES DATA")
print("=" * 60)
jpath = os.path.join(base, 'judges_clean.csv')
jdf = pd.read_csv(jpath, nrows=5)
print(f"Columns: {list(jdf.columns)}")
print(jdf.head(3).to_string(index=False))

