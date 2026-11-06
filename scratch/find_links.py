import urllib.request, re

resp = urllib.request.urlopen('https://devdatalab.org/judicial-data')
html = resp.read().decode('utf-8', errors='ignore')

# Find all links
links = re.findall(r'href="(https?://[^"]*)"', html)
for link in links:
    if any(kw in link.lower() for kw in ['csv', 'zip', 'tar', 'gz', 'dta', 'parquet', 'download', 's3', 'data']):
        print(link)

print("\n--- All hrefs with 'data' or 'download' context ---")
# Find sections about downloading
matches = re.findall(r'(?:ownload|ata table|ata file|\.csv|\.zip|\.dta).{0,300}', html)
for m in matches[:10]:
    clean = re.sub(r'<[^>]+>', ' ', m).strip()
    print(clean[:200])
    print()

