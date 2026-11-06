import urllib.request, re

resp = urllib.request.urlopen('https://devdatalab.org/judicial-data')
html = resp.read().decode('utf-8', errors='ignore')

# Find all links (including relative)
all_links = re.findall(r'href="([^"]*)"', html)
for link in all_links:
    print(link)

