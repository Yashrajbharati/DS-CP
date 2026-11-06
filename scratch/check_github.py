import urllib.request, json

# Check the GitHub repo for data download instructions
url = 'https://api.github.com/repos/devdatalab/paper-justice/contents/'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
resp = urllib.request.urlopen(req)
contents = json.loads(resp.read())
for item in contents:
    t = item["type"]
    n = item["name"]
    print(f"  {t:8s} {n}")

# Also check wiki pages
print("\n--- Checking wiki for data guide ---")
wiki_url = 'https://raw.githubusercontent.com/wiki/devdatalab/paper-justice/User-guide-%E2%80%94-Judicial-bias-data.md'
try:
    req2 = urllib.request.Request(wiki_url, headers={'User-Agent': 'Mozilla/5.0'})
    resp2 = urllib.request.urlopen(req2)
    wiki_content = resp2.read().decode('utf-8')
    print(wiki_content[:3000])
except Exception as e:
    print(f"Wiki fetch error: {e}")
    # Try alternative wiki URL
    alt_url = 'https://raw.githubusercontent.com/wiki/devdatalab/paper-justice/User-guide---Judicial-bias-data.md'
    try:
        req3 = urllib.request.Request(alt_url, headers={'User-Agent': 'Mozilla/5.0'})
        resp3 = urllib.request.urlopen(req3)
        print(resp3.read().decode('utf-8')[:3000])
    except Exception as e2:
        print(f"Alt wiki also failed: {e2}")

