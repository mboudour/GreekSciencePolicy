#!/usr/bin/env python3
"""Step 12: classify the commenters of the verified bills from the comment text
(opengov comments carry no author field), using rules on the accent-free text
of the opening and closing 500 characters (where signatures and self-descriptions
appear), then add per-article counts by commenter type to the outcome data.

Categories (first matching rule wins):
  acad_institution   official academic bodies: senates, rectors' synod, rectorate,
                     deans, department/school assemblies, research-centre boards
  acad_union         faculty, researcher and university-staff unions (ΠΟΣΔΕΠ, researchers' associations, ...)
  acad_individual    self-identified academics/researchers/PhD candidates
  student            students and student associations
  other_organised    other organised actors (unions, chambers, associations, firms)
  individual         everything else

Outputs:
  data/processed/comments_classified.parquet
  data/processed/article_outcomes_v2.parquet
  data/interim/article_outcomes_v2.csv     (upload)
  logs/commenter_summary.txt               (upload)
"""
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC, INTERIM, LOGS = ROOT / "data/processed", ROOT / "data/interim", ROOT / "logs"

RULES = [
    ("acad_institution", [  # speaker cues only (mentions of senates/rectors are common in HE comments)
        r"η συγκλητοσ του (πανεπιστημιου|πολυτεχνειου|ιδρυματοσ|τει|χαροκοπειου|παντειου|ιονιου|αιγαιου)",
        r"αποφαση τησ συγκλητου του", r"συνοδοσ (των )?πρυτανεων", r"η πρυτανικη αρχη του",
        r"εκ μερουσ τησ (συγκλητου|πρυτανικησ αρχησ|κοσμητειασ|γενικησ συνελευσησ|συνελευσησ)",
        r"εκ μερουσ του (τμηματοσ|ιδρυματοσ|πανεπιστημιου|ερευνητικου κεντρου|ινστιτουτου)",
        r"γενικ\w* συνελευσ\w* (του |τησ )?(τμηματοσ|σχολησ).{0,80}(αποφασισε|προτεινει|εκφραζει|ομοφωνα)",
        r"(το|του) τμημα\w* .{0,80}(πανεπιστημιου|πολυτεχνειου)\b.{0,80}(προτεινει|εκφραζει|θεωρει|ζητα|επισημαινει)",
        r"διοικητικο συμβουλιο του ερευνητικου κεντρου", r"το ερευνητικο κεντρο .{0,60}(προτεινει|εκφραζει|θεωρει|ζητα)",
        r"συνοδοσ των προεδρων",
    ]),
    ("acad_union", [
        r"\bποσδεπ\b", r"π\.?ο\.?σ\.?δ\.?ε\.?π", r"συλλογ\w* (μελων )?δ\.?ε\.?π\b", r"ενωση ερευνητων",
        r"συλλογ\w* ερευνητων", r"συλλογ\w* (μελων )?(εδιπ|ετεπ|εεπ|ε\.δ\.ι\.π|ε\.τ\.ε\.π)",
        r"ομοσπονδια .{0,40}(διδακτικου|ερευνητικου|πανεπιστημ)", r"συλλογ\w* διοικητικων υπαλληλων .{0,40}πανεπιστημ",
        r"συλλογ\w* (υποψηφιων διδακτορων|μεταδιδακτορ)",
    ]),
    ("acad_individual", [
        r"\b(ομοτιμοσ |αναπληρωτ\w* |επικουρ\w* )?καθηγητ\w* (του |στο |στη |στην )?(πανεπιστημιου|πολυτεχνειου|τμηματοσ|α\.?ε\.?ι|τει|ε\.?μ\.?π)",
        r"\bμελοσ δ\.?ε\.?π\b", r"\bμελη δ\.?ε\.?π\b", r"\bλεκτορ\w*", r"\bερευνητ\w* [αβγ]['΄`]?\s", r"\bκυρι\w* ερευνητ",
        r"\bυποψηφι\w* διδακτορ", r"\bμεταδιδακτορ", r"\bδιδακτορ\w* (του|στο|στη)\b", r"\bpost-?doc", r"\bphd\b",
        r"\bεδιπ\b", r"\bετεπ\b", r"\bεεπ\b", r"διδασκ\w* (στο|στη|στον) (πανεπιστημι|πολυτεχνει|τμημα)",
        r"ως (μελοσ|καθηγητ)\w* .{0,30}(πανεπιστημι|πολυτεχνει)",
    ]),
    ("student", [
        r"\bειμαι φοιτητ", r"\bωσ φοιτητ", r"\bφοιτητ\w* (του|τησ|στο|στη|στην) ", r"συλλογ\w* φοιτητ",
        r"φοιτητικ\w* (συλλογ|συλλογο|ενωση|παραταξ)", r"\bμεταπτυχιακ\w* φοιτητ",
    ]),
    ("other_organised", [
        r"\bσυλλογ\w*\b", r"\bσωματει\w*", r"\bενωση\b", r"\bομοσπονδι\w*", r"\bεπιμελητηρι\w*",
        r"\bσυνδεσμ\w*", r"\bσυνδικατ\w*", r"\bεταιρει\w* (α\.?ε|ε\.?π\.?ε|ι\.?κ\.?ε)", r"\bα\.?ε\.?\b",
        r"\bινστιτουτ\w*", r"\bφορε\w* μασ\b", r"\bεκ μερουσ τ\w*",
        r"\bγσεε\b", r"\bαδεδυ\b", r"\bολμε\b", r"\bδοε\b", r"\bσεβ\b", r"\bτεε\b", r"\bκεδε\b",
    ]),
]
# three comments whose text identifies the speaker more precisely than the cue that triggered the rule
MANUAL = {211778: "acad_institution", 378984: "acad_institution", 292739: "acad_union"}
COMPILED = [(cat, re.compile("|".join(p))) for cat, p in RULES]
# a first-person singular voice without any collective marker cannot be an academic body or union
FIRST = re.compile(r"\b(ειμαι|εργαζομαι|παρακολουθω|πιστευω|θεωρω|γνωριζω|ζητω|προτεινω|εχω)\b")
COLLECTIVE = re.compile(r"\b(αποφασισε|αποφασιζει|ομοφωνα|ψηφισμα|η συνελευση|η συγκλητοσ|εκ μερουσ|ο συλλογοσ|"
                        r"προτεινουμε|ζητουμε|θεωρουμε|επισημαινουμε|εκφραζουμε)\b")


def norm(s):
    s = unicodedata.normalize("NFD", str(s or "").lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s.replace("ς", "σ")).strip()


def classify(text):
    t = norm(text)
    window = t[:500] + " || " + t[-500:]
    solo = bool(FIRST.search(window)) and not COLLECTIVE.search(window)
    for cat, rx in COMPILED:
        if solo and cat in ("acad_institution", "acad_union"):
            continue
        m = rx.search(window)
        if m:
            return cat, m.group(0)[:60]
    return "individual", ""


def main():
    O = pd.read_parquet(PROC / "article_outcomes.parquet")
    keep = set(O["consultation_id"])
    M = pd.read_parquet(PROC / "comments.parquet")
    M = M[M["consultation_id"].isin(keep)].copy()
    res = M["content"].map(classify)
    M["category"] = [r[0] for r in res]
    M["matched_term"] = [r[1] for r in res]
    M["category"] = [MANUAL.get(i, c) for i, c in zip(M["comment_row_id"], M["category"])]
    M["n_words"] = M["content"].fillna("").str.split().str.len()
    M.drop(columns=["content"]).to_parquet(PROC / "comments_classified.parquet", index=False)

    cats = [c for c, _ in RULES] + ["individual"]
    cnt = (M.pivot_table(index=["consultation_id", "article_id"], columns="category",
                         values="comment_row_id", aggfunc="count", fill_value=0)
             .reindex(columns=cats, fill_value=0).add_prefix("n_").reset_index())
    O2 = O.merge(cnt, on=["consultation_id", "article_id"], how="left")
    for c in cats:
        O2[f"n_{c}"] = O2[f"n_{c}"].fillna(0).astype(int)
    O2.to_parquet(PROC / "article_outcomes_v2.parquet", index=False)
    O2.drop(columns=["cons_body", "law_body"]).to_csv(INTERIM / "article_outcomes_v2.csv", index=False, encoding="utf-8")

    gov = O.drop_duplicates("consultation_id").set_index("consultation_id")["government"]
    M["government"] = M["consultation_id"].map(gov)
    with (LOGS / "commenter_summary.txt").open("w", encoding="utf-8") as f:
        f.write(f"comments on verified bills: {len(M)}\n\n")
        f.write(M["category"].value_counts().to_string() + "\n\n")
        f.write(pd.crosstab(M["government"], M["category"]).to_string() + "\n\n")
        f.write("top matched terms per category:\n")
        for c in cats[:-1]:
            f.write(f"\n[{c}]\n{M.loc[M['category'] == c, 'matched_term'].value_counts().head(12).to_string()}\n")
        f.write("\nsample openings per category (first 160 chars):\n")
        for c in cats:
            s = M[M["category"] == c]
            for t in s["content"].sample(min(8, len(s)), random_state=1):
                f.write(f"[{c}] {' '.join(str(t).split())[:160]}\n")
    print(M["category"].value_counts().to_string())


if __name__ == "__main__":
    main()
