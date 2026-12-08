"""Download the latest 10-K for a few companies from SEC EDGAR (free, public).

    python scripts/download_sec_10ks.py "Your Name your@email.com" AAPL NVDA COST

The SEC requires a User-Agent with your name and email. Files land in data/sec_10k/
as HTML, which the assistant reads directly. Each 10-K is roughly 80 to 150 pages.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

OUT = Path("data/sec_10k")


def get(url: str, ua: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    ua, tickers = sys.argv[1], [t.upper() for t in sys.argv[2:]]
    OUT.mkdir(parents=True, exist_ok=True)
    mapping = json.loads(get("https://www.sec.gov/files/company_tickers.json", ua))
    cik_by_ticker = {v["ticker"]: int(v["cik_str"]) for v in mapping.values()}
    for t in tickers:
        cik = cik_by_ticker.get(t)
        if not cik:
            print(f"  ! unknown ticker {t}")
            continue
        subs = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", ua))
        recent = subs["filings"]["recent"]
        for form, acc, doc, date in zip(recent["form"], recent["accessionNumber"], recent["primaryDocument"], recent["filingDate"]):
            if form == "10-K":
                url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}"
                dest = OUT / f"{t}_10-K_{date}.html"
                dest.write_bytes(get(url, ua))
                print(f"  + {dest.name} ({dest.stat().st_size // 1024} KB)")
                break
        else:
            print(f"  ! no 10-K found for {t}")
        time.sleep(0.5)  # SEC asks for at most 10 requests per second


if __name__ == "__main__":
    main()
