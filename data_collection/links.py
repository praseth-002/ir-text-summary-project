"""List the Wikivoyage pages linked from a page we already have, to pick new pages to scrape.

Run from the project root, after the page has been downloaded by scrape.py:
    python -m data_collection.links                      # links on the Cambodia page
    python -m data_collection.links <wikivoyage url>     # links on another cached page

Pages already listed in scrape.py are left out, so the output shows only candidates.
"""
import hashlib
import os
import sys

from bs4 import BeautifulSoup

CACHE_DIR = os.path.join("data", "raw_pages")
SCRAPER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scrape.py")
PREFIX = "https://en.wikivoyage.org/wiki/"


def main():
    url = sys.argv[1] if len(sys.argv) > 1 else PREFIX + "Cambodia"
    path = os.path.join(CACHE_DIR, hashlib.md5(url.encode()).hexdigest() + ".html")
    if not os.path.exists(path):
        sys.exit(f"{url} is not cached in {CACHE_DIR}/. Add it to scrape.py and run that first.")
    with open(path, encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "html.parser")
    content = max(soup.select("div.mw-parser-output"), key=lambda b: len(b.get_text().split()))

    with open(SCRAPER, encoding="utf-8") as f:
        already = f.read()                              # the URL list of pages we already have

    seen = set()
    for a in content.find_all("a", href=True):
        href = a["href"]
        if not href.startswith(PREFIX):                 # skips external sites and edit links
            continue
        name = href[len(PREFIX):]
        if ":" in name or "#" in name or "?" in name:   # skips File:, Special:, section links
            continue
        if href in seen or f'"{href}"' in already:
            continue
        seen.add(href)
        print(href, "|", a.get_text(strip=True))


if __name__ == "__main__":
    main()
