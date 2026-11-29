#!/usr/bin/env python3
"""Create the tidy folder structure for the GreekSciencePolicy project.

Run from anywhere:
    python3 00_setup_project.py
"""
from pathlib import Path

ROOT = Path("/Users/moses/WorkPlaces/Sharebox3/WorkingProjects/2. Projects/SocSci_Nets/GreekSciencePolicy")

DIRS = [
    "code",                          # all scripts, numbered by pipeline step
    "data/raw/opengov/html",         # untouched HTML pages, one subfolder per ministry site
    "data/raw/opengov/manifests",    # crawl manifests (url -> file, status, timestamp)
    "data/raw/fek",                  # final laws (Government Gazette) - later step
    "data/raw/statements",           # Rectors' Synod, senates, unions, press releases - later step
    "data/raw/grants",               # HFRI / GSRI grants from Dimensions - later step
    "data/interim",                  # parsed but not final tables
    "data/processed",                # analysis-ready tables
    "outputs/tables",
    "outputs/figures",
    "logs",
    "manuscript",
]

README = """# GreekSciencePolicy

Empirical study of how Greek governments practise science policy:
responsiveness of science/higher-education legislation to the scientific community.

## Layout
- code/            numbered pipeline scripts (00_, 01_, ...)
- data/raw/        untouched downloads (never edited)
- data/interim/    parsed intermediate tables
- data/processed/  analysis-ready tables
- outputs/         tables and figures for the manuscript
- logs/            crawl and run logs
- manuscript/      drafts
"""

def main():
    for d in DIRS:
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    readme = ROOT / "README.md"
    if not readme.exists():
        readme.write_text(README, encoding="utf-8")
    print(f"Project ready at: {ROOT}")
    for d in DIRS:
        print("  ", d)

if __name__ == "__main__":
    main()
