"""
JUSTICE-RX: Dataset Downloader
Downloads the DevDataLab eCourts judicial data from Dropbox.
"""
import urllib.request
import os
import re
import json

# The DDL Judicial Data Dropbox folder
DROPBOX_URL = "https://www.dropbox.com/sh/hkcde3z2l1h9mq1/AADRe-BuBQ92ozAJiG7YERdCa"
OUTPUT_DIR = r"c:\Users\yashr\OneDrive\Desktop\DS-CP\data\raw"

# Try to get the folder listing via Dropbox API-style request
url = DROPBOX_URL + "?dl=0"
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
resp = urllib.request.urlopen(req)
html = resp.read().decode('utf-8', errors='ignore')

# Look for embedded JSON data that Dropbox pages often include
# Try to find the shared folder content listing
json_blocks = re.findall(r'initSharedLink\((.*?)\);', html, re.DOTALL)
if json_blocks:
    print(f"Found {len(json_blocks)} JSON block(s)")
    for i, block in enumerate(json_blocks[:2]):
        print(f"\nBlock {i} (first 500 chars):")
        print(block[:500])

# Alternative: look for file entries in the page
file_entries = re.findall(r'"href"\s*:\s*"(/sh/[^"]+)"', html)
for entry in file_entries[:20]:
    print(f"File entry: {entry}")

# Look for subfolder links
subfolder_links = re.findall(r'/sh/hkcde3z2l1h9mq1/[^"?\s]+', html)
for link in sorted(set(subfolder_links))[:30]:
    print(f"Subfolder/file link: {link}")

# Look for any data-related text near links
data_sections = re.findall(r'(?:cases|judge|act|section|district|court)[^<]{0,100}', html, re.IGNORECASE)
for d in data_sections[:20]:
    print(f"Data section: {d.strip()}")

print(f"\nTotal HTML length: {len(html)}")
