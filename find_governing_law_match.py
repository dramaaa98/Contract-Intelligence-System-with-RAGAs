# find_governing_law_match.py
from app.startup import build_app_state
from app.structured_fields import extract_governing_law

state = build_app_state(max_contracts=None)

found = 0
for title, text in state.contract_full_text.items():
    result = extract_governing_law(text)
    if result:
        value, start, length = result
        print(f"{title!r}\n  value={value!r} at pos={start}\n")
        found += 1
    if found >= 3:
        break