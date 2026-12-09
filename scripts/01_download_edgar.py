"""Download SEC 8-K and 8-K/A primary documents for a sample of amending companies.

Sampling: companies that filed at least one 8-K/A during 2024 (EDGAR full-text
search), then every 8-K and 8-K/A those companies filed in the study window.
SEC fair-access policy: declared User-Agent and at most 10 requests per second.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifest.csv"

USER_AGENT = os.environ.get("EDGAR_USER_AGENT", "").strip()
MIN_INTERVAL = 0.125  # 8 requests per second, under the SEC limit of 10

WINDOW_START = "2023-01-01"
WINDOW_END = "2025-06-30"

_session = requests.Session()
_session.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})
_last_call = 0.0


def get(url: str, retries: int = 4) -> requests.Response:
    global _last_call
    for attempt in range(retries):
        wait = MIN_INTERVAL - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()
        resp = _session.get(url, timeout=30)
        if resp.status_code == 200:
            return resp
        if resp.status_code in (429, 503):
            time.sleep(2 ** attempt)
            continue
        resp.raise_for_status()
    resp.raise_for_status()
    return resp


def amending_ciks(year: int) -> list[str]:
    ciks: set[str] = set()
    start = 0
    while True:
        url = (
            "https://efts.sec.gov/LATEST/search-index?forms=8-K/A&dateRange=custom"
            f"&startdt={year}-01-01&enddt={year}-12-31&from={start}"
        )
        hits = get(url).json()["hits"]
        batch = hits["hits"]
        if not batch:
            break
        for h in batch:
            ciks.update(c.lstrip("0") for c in h["_source"]["ciks"])
        start += len(batch)
        if start >= hits["total"]["value"]:
            break
    return sorted(ciks)


def company_filings(cik: str) -> list[dict]:
    data = get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json").json()
    recent = data["filings"]["recent"]
    rows = []
    for i, form in enumerate(recent["form"]):
        if form not in ("8-K", "8-K/A"):
            continue
        filed = recent["filingDate"][i]
        if not (WINDOW_START <= filed <= WINDOW_END):
            continue
        rows.append(
            {
                "cik": cik,
                "company": data.get("name", ""),
                "sic": data.get("sic", ""),
                "form": form,
                "accession": recent["accessionNumber"][i],
                "filing_date": filed,
                "acceptance": recent["acceptanceDateTime"][i],
                "report_date": recent["reportDate"][i],
                "items": recent["items"][i],
                "primary_doc": recent["primaryDocument"][i],
            }
        )
    return rows


def main() -> None:
    if not USER_AGENT or "@" not in USER_AGENT:
        raise SystemExit(
            "Set EDGAR_USER_AGENT to a contact string SEC can use, "
            "for example: export EDGAR_USER_AGENT='Name name@example.com'"
        )
    _session.headers["User-Agent"] = USER_AGENT
    ap = argparse.ArgumentParser()
    ap.add_argument("--companies", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    ciks = amending_ciks(2024)
    print(f"{len(ciks)} companies filed an 8-K/A in 2024")
    random.Random(args.seed).shuffle(ciks)

    rows: list[dict] = []
    for cik in tqdm(ciks[: args.companies], desc="submissions"):
        try:
            rows.extend(company_filings(cik))
        except requests.HTTPError as exc:
            print(f"skip CIK {cik}: {exc}")
    df = pd.DataFrame(rows)
    df = df[df["primary_doc"].str.lower().str.endswith((".htm", ".html", ".txt"))]

    paths = []
    for r in tqdm(df.itertuples(), total=len(df), desc="documents"):
        dest = RAW / r.cik / f"{r.accession}.html"
        if not dest.exists():
            url = (
                f"https://www.sec.gov/Archives/edgar/data/{int(r.cik)}/"
                f"{r.accession.replace('-', '')}/{r.primary_doc}"
            )
            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(get(url).content)
            except requests.HTTPError as exc:
                print(f"skip {url}: {exc}")
                paths.append(None)
                continue
        paths.append(str(dest.relative_to(ROOT)))
    df["path"] = paths
    df = df.dropna(subset=["path"])
    df.to_csv(MANIFEST, index=False)
    meta = {
        "user_agent": USER_AGENT,
        "window": [WINDOW_START, WINDOW_END],
        "amending_companies_2024": len(ciks),
        "sampled_companies": int(df["cik"].nunique()),
        "filings": len(df),
        "forms": df["form"].value_counts().to_dict(),
        "seed": args.seed,
        "downloaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (ROOT / "data" / "download_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
