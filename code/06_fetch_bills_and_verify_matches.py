#!/usr/bin/env python3
"""Step 06: fetch the Parliament pages and submitted-bill PDFs of candidate
matches and verify each consultation-bill match by article-title overlap.

Candidates: rank 1 if confident (sim >= 0.5 and margin >= 0.1), otherwise
ranks 1-3. Verification: share of the consultation's article titles found
verbatim (letters and digits only) in the text of the submitted bill.

Outputs:
  data/raw/parliament/bill_pages/<law_id>.html
  data/raw/parliament/bill_pdfs/<law_id>.pdf, bill_txt/<law_id>.txt
  data/interim/bill_documents.csv        all document links per bill page
  data/interim/match_verification.csv    one row per consultation-candidate (upload)
  data/processed/consultation_bill_link.csv  chosen bill per consultation (upload)
"""
import re
import time
import unicodedata
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

ROOT = Path("/Users/moses/WorkPlaces/Sharebox3/WorkingProjects/2. Projects/SocSci_Nets/GreekSciencePolicy")
RAW = ROOT / "data/raw/parliament"
INTERIM, PROC = ROOT / "data/interim", ROOT / "data/processed"
BASE = "https://www.hellenicparliament.gr/Nomothetiko-Ergo/Anazitisi-Nomothetikou-Ergou"
HEADERS = {"User-Agent": "Academic research (Northwestern University; Moses.Boudourides@northwestern.edu)"}
BILL_LABEL = re.compile(r"διαταξεις σχεδιου|σχεδιο νομου|σχεδιο ή προτασης|^σχεδιο")
NOT_BILL = re.compile(r"ψηφισ|μετα την|τροπολογ|εκθεση|πρακτικ")
DELAY = 1.0


def norm(s):
    s = unicodedata.normalize("NFD", str(s or "").lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s).strip()


def squash(s):
    return re.sub(r"[^0-9a-zα-ω]", "", norm(s).replace("ς", "σ"))


def get(session, url, path, binary=False):
    if path.exists():
        return path.read_bytes() if binary else path.read_text(encoding="utf-8")
    r = session.get(url, timeout=120)
    r.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    if binary:
        path.write_bytes(r.content)
    else:
        path.write_text(r.text, encoding="utf-8")
    time.sleep(DELAY)
    return r.content if binary else r.text


def doc_links(html):
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for a in soup.find_all("a", href=True):
        if not a["href"].lower().endswith(".pdf"):
            continue
        label = a.get_text(" ", strip=True)
        img = a.find("img")
        if (not label or label.lower() == ".pdf") and img is not None:
            label = img.get("alt", "") or img.get("title", "")
        if not label or label.lower() == ".pdf":
            row = a.find_parent(["tr", "li", "div"])
            label = row.get_text(" ", strip=True) if row else ""
        out.append({"label": label[:200], "href": urljoin(BASE, a["href"])})
    return out


def pdf_text(pdf_path, txt_path):
    if txt_path.exists():
        return txt_path.read_text(encoding="utf-8")
    try:
        txt = "\n".join((p.extract_text() or "") for p in PdfReader(str(pdf_path)).pages)
    except Exception as e:
        txt = ""
        print("pdf error", pdf_path.name, e)
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.write_text(txt, encoding="utf-8")
    return txt


def cons_titles(arts):
    out = []
    for t in arts.loc[~arts["is_heading"], "article_title"].head(80):
        t = re.sub(r"^\s*αρθρο\s*[\dα-ω΄']+\s*[\.:–\-—]*\s*", "", norm(t))
        if len(t.split()) >= 4:
            out.append(squash(t))
    return out


def main():
    M = pd.read_csv(INTERIM / "consultation_bill_matches.csv")
    M = M[M["rank"] > 0]
    r2 = M[M["rank"] == 2].set_index("consultation_id")["score"]
    top = M[M["rank"] == 1].copy()
    top["margin"] = top["score"] - top["consultation_id"].map(r2).fillna(0)
    confident = set(top.loc[(top["sim"] >= 0.5) & (top["margin"] >= 0.1), "consultation_id"])
    cand = M[(M["rank"] == 1) | ~M["consultation_id"].isin(confident)]

    A = pd.read_parquet(PROC / "articles.parquet", columns=["consultation_id", "order", "article_title", "is_heading"])
    s = requests.Session(); s.headers.update(HEADERS)
    docs, ver = [], []
    for i, (lid, g) in enumerate(cand.groupby("law_id"), start=1):
        try:
            html = get(s, f"{BASE}?law_id={lid}", RAW / "bill_pages" / f"{lid}.html")
        except Exception as e:
            print("page error", lid, e); continue
        links = doc_links(html)
        for d in links:
            docs.append({"law_id": lid, **d})
        bill = [d for d in links if BILL_LABEL.search(norm(d["label"])) and not NOT_BILL.search(norm(d["label"]))]
        text = ""
        if bill:
            try:
                pdf = RAW / "bill_pdfs" / f"{lid}.pdf"
                get(s, bill[0]["href"], pdf, binary=True)
                text = pdf_text(pdf, RAW / "bill_txt" / f"{lid}.txt")
            except Exception as e:
                print("pdf download error", lid, e)
        sq = squash(text)
        for _, row in g.iterrows():
            titles = cons_titles(A[A["consultation_id"] == row["consultation_id"]].sort_values("order"))
            found = sum(1 for t in titles if t and t in sq)
            ver.append({"consultation_id": row["consultation_id"], "rank": row["rank"], "law_id": lid,
                        "bill_title": row["bill_title"], "phase": row["phase"], "sim": row["sim"],
                        "has_bill_pdf": bool(bill), "text_chars": len(text),
                        "n_titles": len(titles), "n_found": found,
                        "share_found": round(found / len(titles), 3) if titles else None})
        if i % 20 == 0:
            print(f"bills processed: {i}")

    pd.DataFrame(docs).to_csv(INTERIM / "bill_documents.csv", index=False, encoding="utf-8")
    V = pd.DataFrame(ver).sort_values(["consultation_id", "rank"])
    V.to_csv(INTERIM / "match_verification.csv", index=False, encoding="utf-8")

    best = (V.sort_values(["consultation_id", "share_found", "rank"], ascending=[True, False, True])
              .groupby("consultation_id").head(1).copy())
    best["verified"] = best["share_found"].fillna(0) >= 0.3
    best["confident_title_match"] = best["consultation_id"].isin(confident) & (best["rank"] == 1)
    best.to_csv(PROC / "consultation_bill_link.csv", index=False, encoding="utf-8")
    print(f"consultations: {best['consultation_id'].nunique()}; verified (>=30% titles found): "
          f"{int(best['verified'].sum())}; with no bill text: {int((best['text_chars'] == 0).sum())}")


if __name__ == "__main__":
    main()
