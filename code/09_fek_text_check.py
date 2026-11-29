#!/usr/bin/env python3
"""Step 09: check that laws (ΦΕΚ Α΄) can be downloaded from the official,
public et.gr API and have a text layer (no OCR), for 4 laws across governments.

API (free, no key, max 100 requests/minute): https://api.et.gr/apiLAW/1/{year}/{law}/pdf
Output: printed table + data/raw/fek/test/*.pdf (no upload; paste the table)
"""
import time
from pathlib import Path

import requests
from pypdf import PdfReader

ROOT = Path("/Users/moses/WorkPlaces/Sharebox3/WorkingProjects/2. Projects/SocSci_Nets/GreekSciencePolicy")
OUT = ROOT / "data/raw/fek/test"
HEADERS = {"User-Agent": "Academic research (Northwestern University; Moses.Boudourides@northwestern.edu)"}
TESTS = [(3832, 2010), (4310, 2014), (4485, 2017), (4957, 2022)]  # (law number, year)
URL = "https://api.et.gr/apiLAW/1/{y}/{n}/pdf"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = requests.Session(); s.headers.update(HEADERS)
    print("law\tstatus\tis_pdf\tpages\ttext_chars_first3pages\tfirst_words")
    for n, y in TESTS:
        law = f"Ν.{n}/{y}"
        try:
            r = s.get(URL.format(y=y, n=n), timeout=180)
            is_pdf = r.content[:4] == b"%PDF"
            pages, chars, head = 0, 0, ""
            if is_pdf:
                fp = OUT / f"N_{n}_{y}.pdf"
                fp.write_bytes(r.content)
                rd = PdfReader(str(fp))
                pages = len(rd.pages)
                txt = "".join((p.extract_text() or "") for p in rd.pages[:3])
                chars, head = len(txt), " ".join(txt.split()[:8])
            print(f"{law}\t{r.status_code}\t{is_pdf}\t{pages}\t{chars}\t{head}")
        except Exception as e:
            print(f"{law}\tERROR {type(e).__name__}: {e}")
        time.sleep(1)


if __name__ == "__main__":
    main()
