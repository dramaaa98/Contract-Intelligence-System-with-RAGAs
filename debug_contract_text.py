"""
Print the opening text of specific contracts, by contract_title, so we can
see what phrasing the structured-field regex extractors missed.

Run from the app's directory (wherever `python main.py` normally runs from):

    python debug_contract_text.py

Prints the first 1500 characters of each contract listed below -- edit the
TITLES list to add/remove contracts as needed.
"""

import sys
sys.path.insert(0, ".")

from app.cuad_loader import load_cuad

TITLES = [
    "SmartRxSystemsInc_20180914_1-A_EX1A-6 MAT CTRCT_11351705_EX1A-6 MAT CTRCT_Distributor Agreement",
    "HfEnterprisesInc_20191223_S-1_EX-10.22_11931299_EX-10.22_Development Agreement",
]

print("Loading CUAD (this uses your existing cache, should be fast)...")
raw_docs, _ = load_cuad(source="zenodo", min_answered_clauses=1)

by_title = {doc.metadata["contract_title"]: doc.page_content for doc in raw_docs}

for title in TITLES:
    print("=" * 100)
    print(f"CONTRACT: {title}")
    print("=" * 100)
    text = by_title.get(title)
    if text is None:
        print("  (not found -- check the title matches exactly)")
        continue
    print(text[:1500])
    print()
