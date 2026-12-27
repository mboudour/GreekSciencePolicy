# GreekSciencePolicy

Code and derived data for "Organized Academic Voice in Online Consultations on Greek Science and Higher-Education Laws, 2012–2026".

## Sources
- Consultations and comments: glossAPI, OpenGov Greek Public Deliberations, file `archive_version.parquet`, Hugging Face `glossAPI/OpenGov_Deliberations` (CC BY 4.0; access is gated and requires a Hugging Face account).
- Laws: Government Gazette PDFs from the National Printing House API (`https://api.et.gr/apiLAW/1/{year}/{law}/pdf`).
- Bills and dates: Hellenic Parliament legislative listing.
- Ministers: `data/raw/ministers/minister_tenures.csv` (compiled from cabinet records).

## Running
1. `pip install -r requirements.txt`
2. Log in to Hugging Face (`huggingface-cli login`) after requesting access to the dataset.
3. From the repository root, run the scripts in `code/` in numerical order. Scripts 07–09 are diagnostics and can be skipped. Paths are relative to the repository root.
4. `16_tables_figures.py` reproduces Tables 1–3, the article-change and minister models (Table S4) and Figure 1 (`outputs/`); it reads the public CSVs in `data/interim/` when the parquet files are absent. `17_validation.py` gives the placebo checks and the rule-based classification of positive matches; `18_sensitivity.py` the sensitivity analyses and bootstrap tests (Table S2, `outputs/tables/sensitivity_summary.txt`); `19`–`21` the extension to the consultations posted by part and further checks (`round4_summary.txt`).
5. `22_round5_export.py` needs the comment and law texts: it classifies commenters from the full text, identifies exact and near-duplicate comments, recomputes change and uptake with Gazette page furniture removed, checks law isolation and the science flag, and writes the case file for close reading (`logs/`, not public). `23_round5_analysis.py` runs on the public CSVs alone and writes `outputs/tables/round5_summary.txt` (full-text classification, duplicates, matched-only article change, timing medians, the proportional-hazards check).

## Derived data
`data/interim/*.csv` contain identifiers and computed variables only, not comment texts. `academic_positives_reading.csv` records the reading of the 16 academic-organization positives, with the draft comparison of the six cases consistent with a request (Table S5); `round5_reading_other_positives.csv` the reading of a stratified sample of 40 other positives (Table S6). The three manual corrections of commenter type are applied in step 12 and in `comment_uptake.csv`. Article change is defined for matched articles only.
