#!/usr/bin/env python3
"""Step 02: flag science / research / higher-education articles in ALL archive
consultations and write the processed article and comment tables.

Rules (accent-free lowercase text of article titles):
  1. Keyword stems for higher education and research (see TERMS).
  2. Non-science uses of "ερευν-" (criminal/administrative investigations,
     mineral and hydrocarbon exploration) are deleted before matching.
  3. Section inheritance: an article inherits the flag of the last ΜΕΡΟΣ
     (part) and ΚΕΦΑΛΑΙΟ (chapter) heading preceding it in the consultation.

Outputs:
  data/processed/articles.parquet    all articles, with sci flags (no comments)
  data/processed/comments.parquet    all comments, keyed by consultation/article
  data/processed/consultations.parquet  consultation metadata
  data/interim/sci_consultation_summary.csv  per-consultation counts (upload this)
"""
import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path("/Users/moses/WorkPlaces/Sharebox3/WorkingProjects/2. Projects/SocSci_Nets/GreekSciencePolicy")
PARQUET = ROOT / "data/raw/opengov/hf_v3/archive_version.parquet"
INTERIM = ROOT / "data/interim"
PROCESSED = ROOT / "data/processed"

TERMS = {
    "higher_ed": [
        r"ανωτατ\w* (εκπαιδευτικ|εκπαιδευσ|ιδρυμ|σχολ)", r"τριτοβαθμι", r"πανεπιστημ",
        r"αει\b", r"α\.ε\.ι", r"τει\b", r"τ\.ε\.ι", r"ακαδημαικ", r"μεταπτυχιακ",
        r"διδακτορ", r"φοιτητ", r"ελκε\b", r"ε\.λ\.κ\.ε", r"εθααε", r"εθ\.α\.α\.ε",
        r"αδιπ\b", r"δοατ", r"πρυτ", r"κοσμητ", r"συγκλητ", r"εκλεκτορ",
        r"δεπ\b", r"δ\.ε\.π",
    ],
    "research": [
        r"ερευν", r"ελιδεκ", r"ελ\.ιδ\.ε\.κ", r"γγεκ\b", r"γγετ\b", r"γ\.γ\.ε\.[κτ]",
        r"τεχνολογικης αναπτυξης", r"τεχνοβλαστ",
    ],
}
PATTERNS = {k: re.compile(r"(?<!\w)(" + "|".join(v) + r")") for k, v in TERMS.items()}
EXCLUDE = re.compile(
    r"(εντολ\w* ερευν\w*|ομαδ\w* ερευν\w*|διοικητικ\w* ερευν\w*|εξουσι\w* ερευν\w*"
    r"|μετρ\w* ερευν\w*|ερευνητικ\w* (μεσα|μετρα)|διεξαγωγ\w* ερευν\w*"
    r"|ερευν\w*,? (σε κλαδους|(και )?εκμεταλλευσ\w*|και διαχειρισ\w*)|δικαιωμ\w* (του δημοσιου )?(για )?ερευν\w*"
    r"|ερευν\w* (υδρογονανθρακ|γεωθερμ|λατομ)\w*|σεισμικ\w* ερευν\w*"
    r"|γεωλογικ\w* και μεταλλευτικ\w* ερευν\w*|παρεμποδισ\w* .{0,40}ερευν\w*)")
HEADING = re.compile(r"^\s*(μερος|κεφαλαιο)\b")


def norm(s):
    if s is None:
        return ""
    s = unicodedata.normalize("NFD", str(s).lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s)


def hit(text):
    t = EXCLUDE.sub(" ", text)
    return {k: bool(p.search(t)) for k, p in PATTERNS.items()}


def split_heading(t):
    """Return (heading_text, kind, article_text) for a normalised title."""
    m = HEADING.match(t)
    if not m:
        return "", None, t
    pos = t.find("αρθρο")
    head = t if pos < 0 else t[:pos]
    rest = "" if pos < 0 else t[pos:]
    kind = "part" if head.lstrip().startswith("μερος") else "chapter"
    return head, kind, rest


def main():
    df = pd.read_parquet(PARQUET)
    cons, arts, coms = [], [], []
    for _, r in df.iterrows():
        cid = r["consultation_id"]
        m = r["ministry"] if r["ministry"] is not None else {}
        docs = list(r["documents"]) if r["documents"] is not None else []
        cons.append({
            "consultation_id": cid, "post_id": r["post_id"], "url": r["url"],
            "ministry_code": m.get("code"), "ministry_name": m.get("name"),
            "title": r["title"], "start_date": r["start_date"], "end_date": r["end_date"],
            "start_minister_message": r["start_minister_message"],
            "end_minister_message": r["end_minister_message"],
            "doc_types": ",".join(sorted({d["type"] for d in docs})),
            "law_draft_urls": " | ".join(d["url"] for d in docs if d["type"] == "law_draft"),
            "report_urls": " | ".join(d["url"] for d in docs if d["type"] == "deliberation_report"),
        })
        part = {"higher_ed": False, "research": False}
        chap = {"higher_ed": False, "research": False}
        articles = list(r["articles"]) if r["articles"] is not None else []
        for order, a in enumerate(articles, start=1):
            t = norm(a["title"])
            head, kind, rest = split_heading(t)
            if kind == "part":
                h = hit(head)
                part, chap = h, {"higher_ed": False, "research": False}
                if "κεφαλαιο" in head:
                    chap = h
            elif kind == "chapter":
                chap = hit(head)
            own = hit(rest if kind else t)
            flags = {k: own[k] or part[k] or chap[k] for k in own}
            comments = list(a["comments"]) if a["comments"] is not None else []
            arts.append({
                "consultation_id": cid, "article_id": a["article_id"], "order": order,
                "article_title": a["title"], "article_url": a["url"], "body_text": a["body_text"],
                "n_comments": len(comments), "is_heading": kind is not None,
                "own_higher_ed": own["higher_ed"], "own_research": own["research"],
                "sci_higher_ed": flags["higher_ed"], "sci_research": flags["research"],
                "sci": flags["higher_ed"] or flags["research"],
            })
            for c in comments:
                coms.append({"consultation_id": cid, "article_id": a["article_id"],
                             "comment_row_id": c["comment_row_id"], "date": c["date"],
                             "content": c["content"]})

    for d in (INTERIM, PROCESSED):
        d.mkdir(parents=True, exist_ok=True)
    C, A, M = pd.DataFrame(cons), pd.DataFrame(arts), pd.DataFrame(coms)
    C.to_parquet(PROCESSED / "consultations.parquet", index=False)
    A.to_parquet(PROCESSED / "articles.parquet", index=False)
    M.to_parquet(PROCESSED / "comments.parquet", index=False)

    s = (A.assign(sci_comments=A["n_comments"].where(A["sci"], 0))
           .groupby("consultation_id")
           .agg(n_articles=("sci", "size"), n_sci=("sci", "sum"),
                n_comments=("n_comments", "sum"), sci_comments=("sci_comments", "sum"))
           .reset_index())
    s["sci_share"] = (s["n_sci"] / s["n_articles"]).round(3)
    s = s[s["n_sci"] > 0].merge(C[["consultation_id", "ministry_code", "start_date", "title", "doc_types"]],
                                on="consultation_id")
    s["title"] = s["title"].str.slice(0, 150)
    s = s.sort_values(["sci_share", "n_sci"], ascending=False)
    s.to_csv(INTERIM / "sci_consultation_summary.csv", index=False, encoding="utf-8")
    print(f"consultations {len(C)}, articles {len(A)}, comments {len(M)}")
    print(f"consultations with >=1 sci article: {len(s)}; sci articles: {int(A['sci'].sum())}")


if __name__ == "__main__":
    main()
