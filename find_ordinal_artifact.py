# find_ordinal_artifact.py
import re
from app.startup import build_app_state

state = build_app_state(max_contracts=None)

# The artifact pattern: a digit, optional space, then a split ordinal
# suffix like "t h" or "s t" (a real space *inside* the two letters).
artifact_re = re.compile(r"\d+\s?(?:s\s+t|n\s+d|r\s+d|t\s+h)\b", re.IGNORECASE)

found = 0
for title, text in state.contract_full_text.items():
    m = artifact_re.search(text)
    if m:
        print(f"{title!r}\n  match: {m.group()!r}\n  context: ...{text[max(0,m.start()-40):m.end()+40]}...\n")
        found += 1
    if found >= 5:
        break

print(f"\n{found} contracts found with the split-ordinal artifact.")