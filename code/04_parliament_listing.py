#!/usr/bin/env python3
"""Step 04: list all bills on hellenicparliament.gr (legislative-work search),
page by page, keeping each row's law_id link and row text.

Bill pages carry the documents we need: "Διατάξεις Σχεδίου ή Πρότασης Νόμου"
(bill as submitted), "Αιτιολογική Έκθεση" / "Ανάλυση Συνεπειών Ρύθμισης"
(with the consultation report) and "Ψηφισθέν Νομοσχέδιο". Only matched bills
are fetched in a later step.

Outputs:
  data/raw/parliament/listing_html/page_NNNN.html
  data/interim/parliament_listing.csv   (upload this)
"""
import csv
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

ROOT = Path("/Users/moses/WorkPlaces/Sharebox3/WorkingProjects/2. Projects/SocSci_Nets/GreekSciencePolicy")
HTML = ROOT / "data/raw/parliament/listing_html"
OUT = ROOT / "data/interim/parliament_listing.csv"
BASE = "https://www.hellenicparliament.gr/Nomothetiko-Ergo/Anazitisi-Nomothetikou-Ergou"
HEADERS = {"User-Agent": "Academic research (Northwestern University; Moses.Boudourides@northwestern.edu)"}
LAW_ID = re.compile(r"law_id=([0-9a-fA-F-]{36})")


def rows_from(html):
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for a in soup.find_all("a", href=True):
        m = LAW_ID.search(a["href"])
        if not m:
            continue
        tr = a.find_parent("tr")
        cells = [c.get_text(" ", strip=True) for c in tr.find_all("td")] if tr else []
        out.append({"law_id": m.group(1).lower(), "href": urljoin(BASE, a["href"]),
                    "link_text": a.get_text(" ", strip=True), "title_attr": a.get("title", ""),
                    "cells": " || ".join(cells)})
    return out


def main(max_pages=2000, delay=1.0):
    HTML.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    s = requests.Session(); s.headers.update(HEADERS)
    seen, rows, empty = set(), [], 0
    for page in range(1, max_pages + 1):
        fp = HTML / f"page_{page:04d}.html"
        if fp.exists():
            html = fp.read_text(encoding="utf-8")
        else:
            r = s.get(BASE, params={"pageNo": page}, timeout=60)
            r.raise_for_status()
            html = r.text
            fp.write_text(html, encoding="utf-8")
            time.sleep(delay)
        new = [x for x in rows_from(html) if x["law_id"] not in seen]
        for x in new:
            seen.add(x["law_id"]); x["page"] = page; rows.append(x)
        if page % 25 == 0:
            print(f"page {page}: total bills {len(rows)}")
        empty = empty + 1 if not new else 0
        if empty >= 2:
            break
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["law_id", "page", "link_text", "title_attr", "cells", "href"])
        w.writeheader(); w.writerows(rows)
    print(f"pages read: {page}; bills: {len(rows)}; wrote {OUT}")


if __name__ == "__main__":
    main()
