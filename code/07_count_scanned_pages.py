#!/usr/bin/env python3
"""Step 07: count pages of the downloaded bill PDFs that have no text layer
(scanned images), to estimate OCR runtime. Installs and changes nothing.

Output: logs/scanned_pages.txt (upload this)
"""
from pathlib import Path

from pypdf import PdfReader

ROOT = Path("/Users/moses/WorkPlaces/Sharebox3/WorkingProjects/2. Projects/SocSci_Nets/GreekSciencePolicy")
PDFS = ROOT / "data/raw/parliament/bill_pdfs"
TXT = ROOT / "data/raw/parliament/bill_txt"
LOG = ROOT / "logs/scanned_pages.txt"


def main():
    rows = []
    for pdf in sorted(PDFS.glob("*.pdf")):
        txt = TXT / f"{pdf.stem}.txt"
        chars = len(txt.read_text(encoding="utf-8")) if txt.exists() else 0
        try:
            pages = len(PdfReader(str(pdf)).pages)
        except Exception:
            pages = -1
        mb = pdf.stat().st_size / 1e6
        rows.append((pdf.stem, pages, chars, mb))
    scanned = [r for r in rows if r[2] < 2000]
    pages = sum(r[1] for r in scanned if r[1] > 0)
    with LOG.open("w", encoding="utf-8") as f:
        f.write(f"bill PDFs: {len(rows)}; scanned (text < 2000 chars): {len(scanned)}\n")
        f.write(f"scanned pages total: {pages}; mean per bill: {pages / max(len(scanned), 1):.0f}\n")
        f.write(f"max pages in one bill: {max((r[1] for r in scanned), default=0)}\n")
        f.write(f"rough OCR time at 0.5-1.5 s/page: {pages * 0.5 / 60:.0f}-{pages * 1.5 / 60:.0f} minutes\n\n")
        f.write("law_id\tpages\ttext_chars\tMB\n")
        for r in sorted(scanned, key=lambda r: -r[1]):
            f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]:.1f}\n")
    print(open(LOG, encoding="utf-8").read().split("\n\n")[0])


if __name__ == "__main__":
    main()
