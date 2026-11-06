"""
Download DevDataLab judicial case data from Dropbox.
The data is organized as: cases/cases_YYYY.dta (Stata format)

We'll download by constructing direct download URLs.
Dropbox shared folders can be downloaded by modifying the URL with dl=1.
"""
import urllib.request
import os

OUTPUT_DIR = r"c:\Users\yashr\OneDrive\Desktop\DS-CP\data\raw"

# The main Dropbox shared folder
# https://www.dropbox.com/sh/hkcde3z2l1h9mq1/AADRe-BuBQ92ozAJiG7YERdCa?dl=0
# To download the entire folder as zip, we can use dl=1

# Try downloading the whole folder as a zip
zip_url = "https://www.dropbox.com/sh/hkcde3z2l1h9mq1/AADRe-BuBQ92ozAJiG7YERdCa?dl=1"
zip_path = os.path.join(OUTPUT_DIR, "ddl_judicial_data.zip")

print(f"Attempting to download DDL Judicial Data zip...")
print(f"URL: {zip_url}")
print(f"Destination: {zip_path}")

# Create a custom opener with redirect following
opener = urllib.request.build_opener(urllib.request.HTTPRedirectHandler)

try:
    req = urllib.request.Request(zip_url, headers={
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    })
    
    # Follow redirects and download
    response = urllib.request.urlopen(req, timeout=30)
    
    # Check content type and size
    content_type = response.headers.get('Content-Type', 'unknown')
    content_length = response.headers.get('Content-Length', 'unknown')
    print(f"Content-Type: {content_type}")
    print(f"Content-Length: {content_length}")
    
    # Check if it's actually a zip/binary
    if 'text/html' in content_type:
        print("Got HTML page instead of zip - Dropbox requires browser auth for large folders.")
        # Read first bit
        first_bytes = response.read(2000)
        print(f"First 500 chars: {first_bytes[:500]}")
    else:
        # Actually downloading the file
        total = int(content_length) if content_length != 'unknown' else 0
        downloaded = 0
        with open(zip_path, 'wb') as f:
            while True:
                chunk = response.read(1024 * 1024)  # 1MB chunks
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded / total * 100
                    print(f"\rDownloaded: {downloaded / 1024 / 1024:.1f} MB / {total / 1024 / 1024:.1f} MB ({pct:.1f}%)", end="", flush=True)
                else:
                    print(f"\rDownloaded: {downloaded / 1024 / 1024:.1f} MB", end="", flush=True)
        
        print(f"\nDownload complete: {zip_path} ({downloaded / 1024 / 1024:.1f} MB)")
        
except Exception as e:
    print(f"Download error: {e}")
    print("\nThe Dropbox shared folder may require manual download.")
    print("Please open this URL in your browser:")
    print(f"  {zip_url.replace('dl=1', 'dl=0')}")
    print(f"Then click 'Download' and save to: {OUTPUT_DIR}")

