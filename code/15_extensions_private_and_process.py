#!/usr/bin/env python3
"""Step 15: data for the two extensions.

RQ1b  Flag provisions on private / market-based higher education in every
      article of the verified bills: non-state universities and foreign
      branches (ΝΠΠΕ), colleges and post-secondary centres, professional
      equivalence, tuition fees, fee-charging/foreign-language programmes,
      private funding. Rule: a term in the article title, or >= 2 term hits
      in the first 3,000 characters of the article text.

RQ4   Legislative process.
      (a) all laws 2012-2026 in the Parliament listing: days from submission
          to vote; science/HE law flag from title keywords;
      (b) the verified bills: consultation length, gap from consultation end
          to submission, days to vote, number of amendments (τροπολογίες) and
          committee sessions from the bill pages (cached; missing pages are
          fetched politely), and whether a consultation report was posted.

Outputs (upload all three):
  data/interim/article_flags_private.csv
  data/interim/bill_process.csv
  data/interim/all_laws_speed.csv
"""
import re
import time
import unicodedata
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path("/Users/moses/WorkPlaces/Sharebox3/WorkingProjects/2. Projects/SocSci_Nets/GreekSciencePolicy")
PROC, INTERIM, PAGES = ROOT / "data/processed", ROOT / "data/interim", ROOT / "data/raw/parliament/bill_pages"
BASE = "https://www.hellenicparliament.gr/Nomothetiko-Ergo/Anazitisi-Nomothetikou-Ergou"
HEADERS = {"User-Agent": "Academic research (Northwestern University; Moses.Boudourides@northwestern.edu)"}

PRIVATE = re.compile("|".join([
    r"μη κρατικ\w* (πανεπιστημ|ανωτατ|ιδρυμ)", r"ιδιωτικ\w* (πανεπιστημ|ανωτατ|ιδρυμ\w* ανωτατ)",
    r"κολλεγι|κολεγι", r"παραρτημ\w* .{0,40}(πανεπιστημ|ανωτατ|ιδρυματ)", r"ν\.?π\.?π\.?ε\b",
    r"νομικ\w* προσωπ\w* πανεπιστημιακ\w* εκπαιδευσ", r"διδακτρ", r"κεντρ\w* μεταλυκειακ",
    r"επαγγελματικ\w* ισοδυναμι", r"(ξεν|αλλοδαπ)\w* (πανεπιστημ|ιδρυμ)", r"ξενογλωσσ\w* προγραμμ",
    r"ιδιωτ\w* χρηματοδοτ", r"εσοδ\w* απο ιδιωτ",
]))
NOT_SCI = re.compile(r"ερευν\w*,? (και )?(εκμεταλλευσ|διαχειρισ)\w*|εντολ\w* ερευν\w*|ερευν\w* (υδρογονανθρακ|γεωθερμ)\w*|"
                     r"(γεωλογικ|μεταλλευτικ)\w* ερευν\w*|ερευν\w* και διασωσ\w*")
SCI_TITLE = re.compile(r"ανωτατ\w* (εκπαιδευ|ιδρυμ|σχολ)|πανεπιστημ|τριτοβαθμι|ερευν|"
                       r"τεχνολογικ\w* αναπτυξ|α\.?ε\.?ι\b|τ\.?ε\.?ι\b|ελιδεκ|ελληνικο ιδρυμα ερευνασ")


def norm(s):
    s = unicodedata.normalize("NFD", str(s or "").lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s.replace("ς", "σ")).strip()


def rq1b():
    O = pd.read_parquet(PROC / "article_outcomes_v2.parquet",
                        columns=["consultation_id", "article_id", "article_title", "cons_body"])
    rows = []
    for r in O.itertuples():
        t, b = norm(r.article_title), norm(r.cons_body)[:3000]
        mt = PRIVATE.search(t)
        hits = PRIVATE.findall(b)
        flag = bool(mt) or len(hits) >= 2
        rows.append({"consultation_id": r.consultation_id, "article_id": r.article_id, "private_he": flag,
                     "term": (mt.group(0) if mt else (hits[0] if hits else ""))})
    F = pd.DataFrame(rows)
    F.to_csv(INTERIM / "article_flags_private.csv", index=False, encoding="utf-8")
    print(f"RQ1b: private/market articles {int(F['private_he'].sum())} of {len(F)} in "
          f"{F.loc[F['private_he'], 'consultation_id'].nunique()} bills")


def page(session, lid):
    fp = PAGES / f"{lid}.html"
    if fp.exists():
        return fp.read_text(encoding="utf-8")
    r = session.get(f"{BASE}?law_id={lid}", timeout=120)
    r.raise_for_status()
    PAGES.mkdir(parents=True, exist_ok=True)
    fp.write_text(r.text, encoding="utf-8")
    time.sleep(1)
    return r.text


def rq4():
    # (a) all laws from the listing
    L = pd.read_csv(INTERIM / "parliament_listing.csv")
    c = L["cells"].fillna("").str.split(r" \|\| ", expand=True, regex=True)
    L["title"], L["type"], L["ministry"], L["phase"] = c[0], c[1], c[5], c[6]
    L["sub_date"] = pd.to_datetime(c[2], dayfirst=True, errors="coerce")
    L["vote_date"] = pd.to_datetime(c[3], dayfirst=True, errors="coerce")
    L = L[(L["type"] == "Νόμος") & L["sub_date"].between("2012-06-20", "2026-12-31")].copy()
    L["days_to_vote"] = (L["vote_date"] - L["sub_date"]).dt.days
    L["sci_title"] = L["title"].map(lambda t: bool(SCI_TITLE.search(NOT_SCI.sub(" ", norm(t)))))
    L["law_no"] = L["phase"].str.extract(r"Ν\.?\s*(\d{3,4})")[0]
    L[["law_id", "law_no", "title", "ministry", "sub_date", "vote_date", "days_to_vote", "sci_title"]] \
        .to_csv(INTERIM / "all_laws_speed.csv", index=False, encoding="utf-8")
    print(f"RQ4a: laws {len(L)}; science/HE by title {int(L['sci_title'].sum())}")

    # (b) verified bills
    K = pd.read_csv(PROC / "consultation_law_link.csv")
    K = K[K["verified"]]
    C = pd.read_parquet(PROC / "consultations.parquet")[["consultation_id", "start_date", "end_date", "doc_types"]]
    K = K.merge(C, on="consultation_id", how="left")
    s = requests.Session(); s.headers.update(HEADERS)
    rows = []
    for r in K.itertuples():
        try:
            html = page(s, r.law_id)
        except Exception as e:
            print("page error", r.law_id, e); html = ""
        soup = BeautifulSoup(html, "html.parser")
        text = soup.get_text(" ", strip=True)
        n_amend = len({a["href"] for a in soup.find_all("a", href=True)
                       if "τροπολογ" in norm(a.get_text(" ", strip=True))})
        m_sess = re.search(r"Σχετικές Συνεδριάσεις Επιτροπής(.{0,600})", text)
        n_sess = len(re.findall(r"\d{2}/\d{2}/\d{4}", m_sess.group(1))) if m_sess else None
        sub = re.search(r"Ημ\.\s*Κατάθεσης:?\s*(\d{2}/\d{2}/\d{4})", text)
        vote = re.search(r"Ημ\.\s*Ψήφισης:?\s*(\d{2}/\d{2}/\d{4})", text)
        sub = pd.to_datetime(sub.group(1), dayfirst=True) if sub else pd.NaT
        vote = pd.to_datetime(vote.group(1), dayfirst=True) if vote else pd.NaT
        st, en = pd.to_datetime(r.start_date), pd.to_datetime(r.end_date)
        rows.append({"consultation_id": r.consultation_id, "law_id": r.law_id, "law_no": r.law_no,
                     "cons_days": (en - st).days, "gap_to_submission": (sub - en).days if pd.notna(sub) else None,
                     "days_to_vote": (vote - sub).days if pd.notna(sub) and pd.notna(vote) else None,
                     "n_amendments": n_amend, "n_committee_sessions": n_sess,
                     "has_report": "deliberation_report" in str(r.doc_types)})
    P = pd.DataFrame(rows)
    P.to_csv(INTERIM / "bill_process.csv", index=False, encoding="utf-8")
    print(f"RQ4b: bills {len(P)}; with dates {int(P['days_to_vote'].notna().sum())}")


if __name__ == "__main__":
    rq1b()
    rq4()
