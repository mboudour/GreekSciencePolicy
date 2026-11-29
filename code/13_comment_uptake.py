#!/usr/bin/env python3
"""Step 13: comment uptake by text reuse (one outcome per comment).

For every comment on a matched, non-coarse article of a verified bill:
  new      = word 5-grams in the final-law article that are NOT in the draft bill
             (any article of the consultation draft)
  own      = word 5-grams of the comment that are NOT in the draft bill
  generic  = 5-grams found in more than DF_MAX final-law articles overall
             (legal boilerplate), removed from both sets
  uptake_count = |own ∩ new| ; uptake = uptake_count >= MIN_SHARED
Placebo: the same computation against the final text of a randomly chosen other
matched article of the same bill (chance level of reuse).

Outputs:
  data/processed/comment_uptake.parquet
  data/interim/comment_uptake.csv     (upload)
  logs/uptake_summary.txt             (upload)
"""
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/moses/WorkPlaces/Sharebox3/WorkingProjects/2. Projects/SocSci_Nets/GreekSciencePolicy")
PROC, INTERIM, LOGS = ROOT / "data/processed", ROOT / "data/interim", ROOT / "logs"
K, DF_MAX, MIN_SHARED = 5, 20, 2
rng = np.random.default_rng(1)


def norm(s):
    s = re.sub(r"-\s*\n\s*", "", str(s or ""))
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn").replace("ς", "σ")
    return re.sub(r"[^0-9a-zα-ω]+", " ", s).strip()


def grams(s):
    w = norm(s).split()
    return {" ".join(w[i:i + K]) for i in range(len(w) - K + 1)}


def main():
    O = pd.read_parquet(PROC / "article_outcomes_v2.parquet")
    O = O[O["matched"] & ~O["coarse"]].copy()
    Mc = pd.read_parquet(PROC / "comments_classified.parquet")[["consultation_id", "article_id", "comment_row_id", "category", "n_words"]]
    M = pd.read_parquet(PROC / "comments.parquet")[["consultation_id", "article_id", "comment_row_id", "content"]]
    M = M.merge(Mc, on=["consultation_id", "article_id", "comment_row_id"], how="inner")
    M = M.merge(O[["consultation_id", "article_id"]], on=["consultation_id", "article_id"], how="inner")

    # boilerplate: document frequency over all final-law articles
    O["g_final"] = O["law_body"].map(grams)
    df = Counter(g for s in O["g_final"] for g in s)
    generic = {g for g, c in df.items() if c > DF_MAX}
    # draft vocabulary per bill (all draft articles of the consultation)
    A = pd.read_parquet(PROC / "articles.parquet", columns=["consultation_id", "body_text"])
    draft_vocab = {cid: set().union(*[grams(b) for b in g["body_text"].fillna("")])
                   for cid, g in A[A["consultation_id"].isin(O["consultation_id"])].groupby("consultation_id")}
    O["g_new"] = [ (gf - draft_vocab.get(cid, set())) - generic for gf, cid in zip(O["g_final"], O["consultation_id"])]
    new_by = {(r.consultation_id, r.article_id): r.g_new for r in O.itertuples()}
    others = {cid: list(g["article_id"]) for cid, g in O.groupby("consultation_id")}
    meta = O.set_index(["consultation_id", "article_id"])[["government", "ministry_code", "sci", "sci_higher_ed",
                                                           "sci_research", "change", "body_len"]]

    rows = []
    for r in M.itertuples():
        own = (grams(r.content) - draft_vocab.get(r.consultation_id, set())) - generic
        new = new_by[(r.consultation_id, r.article_id)]
        up = len(own & new)
        pool = [a for a in others[r.consultation_id] if a != r.article_id]
        pl = len(own & new_by[(r.consultation_id, pool[rng.integers(len(pool))])]) if pool else np.nan
        rows.append({"consultation_id": r.consultation_id, "article_id": r.article_id,
                     "comment_row_id": r.comment_row_id, "category": r.category, "n_words": r.n_words,
                     "n_own": len(own), "n_new_in_article": len(new), "uptake_count": up,
                     "uptake": up >= MIN_SHARED, "uptake_share": up / len(own) if own else 0.0,
                     "placebo_count": pl, "placebo": (pl >= MIN_SHARED) if pl == pl else np.nan})
    U = pd.DataFrame(rows).join(meta, on=["consultation_id", "article_id"])
    U.to_parquet(PROC / "comment_uptake.parquet", index=False)
    U.to_csv(INTERIM / "comment_uptake.csv", index=False, encoding="utf-8")

    with (LOGS / "uptake_summary.txt").open("w", encoding="utf-8") as f:
        f.write(f"comments analysed: {len(U)}; boilerplate 5-grams removed: {len(generic)}\n")
        f.write(f"uptake rate: {U['uptake'].mean():.4f}; placebo rate: {U['placebo'].mean():.4f}\n\n")
        f.write("by category (uptake, placebo, n):\n")
        f.write(U.groupby("category").agg(uptake=("uptake", "mean"), placebo=("placebo", "mean"),
                                          n=("uptake", "size")).round(4).to_string() + "\n\n")
        f.write("by government:\n")
        f.write(U.groupby("government").agg(uptake=("uptake", "mean"), placebo=("placebo", "mean"),
                                            n=("uptake", "size")).round(4).to_string() + "\n")
    print(open(LOGS / "uptake_summary.txt", encoding="utf-8").read())


if __name__ == "__main__":
    main()
