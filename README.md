# GreekSciencePolicy

Code and derived data for "Who Is Heard in Science and Higher-Education Lawmaking? Textual Uptake from Greek Online Consultations, 2012–2026".

## Sources
- Consultations and comments: glossAPI, OpenGov Greek Public Deliberations, file `archive_version.parquet`, Hugging Face `glossAPI/OpenGov_Deliberations` (CC BY 4.0; access is gated and requires a Hugging Face account).
- Laws: Government Gazette PDFs from the National Printing House API (`https://api.et.gr/apiLAW/1/{year}/{law}/pdf`).
- Bills and dates: Hellenic Parliament legislative listing.
- Ministers: `data/raw/ministers/minister_tenures.csv` (compiled from cabinet records).

## Running
1. `pip install -r requirements.txt`
2. Log in to Hugging Face (`huggingface-cli login`) after requesting access to the dataset.
3. From the repository root, run the scripts in `code/` in numerical order. Scripts 07–09 are diagnostics and can be skipped. Paths are relative to the repository root.
4. `16_tables_figures.py` reproduces Tables 1–4, Table A1, Table A2 and Figure 1 (`outputs/`); `17_validation.py` the placebo checks and the rule-based classification of positive matches; `18_sensitivity.py` the sensitivity analyses and bootstrap tests in the text and Table S2 (`outputs/tables/sensitivity_summary.txt`).

## Derived data
`data/interim/*.csv` contain identifiers and computed variables only, not comment texts. `academic_positives_reading.csv` records the reading of the 16 academic-organization positives (Table S5).
