"""
Standalone Mistral API sanity check -- completely independent of the RAG
app, RAGAS, rate limiters, or retry logic. Run this on its own:

    python test_mistral_quota.py

If this single, isolated request still 429s, the problem is your account's
quota/usage, not anything in the app's code -- no amount of pacing,
backoff, or concurrency fixes will help until the quota resets or the
plan/limits change. Check the response body printed below and compare
against https://admin.mistral.ai/plateforme/limits and your usage/billing
page for the actual reset time and quota type (requests vs tokens,
per-second vs daily/monthly).
"""

import os
import sys
import time

import httpx

API_KEY = os.environ.get("MISTRAL_API_KEY") or input("Mistral API key: ").strip()
MODEL = os.environ.get("MISTRAL_MODEL", "mistral-small-latest")

print(f"Sending one request to Mistral (model={MODEL}) ...")
start = time.monotonic()

try:
    resp = httpx.post(
        "https://api.mistral.ai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say OK."}],
            "max_tokens": 5,
        },
        timeout=30,
    )
except httpx.RequestError as exc:
    print(f"Network-level failure before we even got a response: {exc}")
    sys.exit(1)

elapsed = time.monotonic() - start
print(f"Status: {resp.status_code}  (took {elapsed:.2f}s)")
print("Headers of interest:")
for h in ("retry-after", "x-ratelimit-limit", "x-ratelimit-remaining", "x-ratelimit-reset"):
    if h in resp.headers:
        print(f"  {h}: {resp.headers[h]}")

print("\nBody:")
print(resp.text)

if resp.status_code == 429:
    print(
        "\n--> 429 on a single isolated request with no prior traffic in "
        "this process. This is a quota/usage issue on the account, not a "
        "pacing issue -- check https://admin.mistral.ai/plateforme/limits "
        "and your usage/billing dashboard for the reset time and whether "
        "a spend cap or trial credit limit has been hit."
    )
elif resp.status_code == 200:
    print("\n--> Success. The account can currently make requests.")