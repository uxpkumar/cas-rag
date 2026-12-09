"""Extract text, segment into propositions, and arrange filings into version chains.

A chain is one reported event: an original 8-K plus any 8-K/A that amends it
(same company, same report date). Each version is valid from its EDGAR
acceptance time until the next version of the same chain is accepted.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casrag.paths import CORPUS as OUT, DATA  # noqa: E402
from casrag.text import content_hash, html_to_text, segment_many  # noqa: E402


def _items(s) -> set[str]:
    return {x.strip() for x in str(s).split(",") if x.strip() and x != "nan"}


def assign_chains(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("accepted_ts").reset_index(drop=True)
    chain_of: dict[int, str] = {}
    originals: dict[tuple[str, str], list[int]] = {}
    for i, r in df.iterrows():
        key = (r.cik, r.report_date)
        if r.form == "8-K" or key not in originals:
            originals.setdefault(key, []).append(i)
            chain_of[i] = r.accession
            continue
        cands = originals[key]
        best = max(cands, key=lambda j: (len(_items(df.at[j, "items"]) & _items(r["items"])), j))
        chain_of[i] = chain_of[best]
    df["chain_id"] = [chain_of[i] for i in range(len(df))]
    df["version_no"] = df.groupby("chain_id").cumcount() + 1
    nxt = df.groupby("chain_id")["accepted_ts"].shift(-1)
    df["valid_from"] = df["accepted_ts"]
    df["valid_to"] = nxt.fillna(np.inf)
    return df


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(DATA / "manifest.csv", dtype=str)
    accepted = pd.to_datetime(man["acceptance"], utc=True)
    man["accepted_ts"] = (accepted - pd.Timestamp(0, tz="UTC")) / pd.Timedelta(seconds=1)
    man["report_date"] = man["report_date"].fillna(man["filing_date"])

    texts = []
    for p in tqdm(man["path"], desc="extract"):
        texts.append(html_to_text((ROOT / p).read_bytes()))
    man["n_chars"] = [len(t) for t in texts]

    units = segment_many(texts, n_process=8)
    man["n_props"] = [len(u) for u in units]
    keep = man["n_props"] > 0
    print(f"dropped {int((~keep).sum())} filings with no extractable prose")
    man = man[keep].copy()
    units = [u for u, k in zip(units, keep) if k]

    man["version_id"] = man["accession"]
    man = assign_chains(man.reset_index(drop=True).assign(units=pd.Series(units, dtype=object)))
    rows = []
    for r in man.itertuples():
        for idx, unit in enumerate(r.units):
            rows.append((r.version_id, idx, unit, content_hash(unit)))
    props = pd.DataFrame(rows, columns=["version_id", "idx", "text", "hash"])
    versions = man.drop(columns=["units"])
    versions.to_parquet(OUT / "versions.parquet", index=False)
    props.to_parquet(OUT / "props.parquet", index=False)

    chains = versions.groupby("chain_id").size()
    filings_per_hash = props.drop_duplicates(["version_id", "hash"]).groupby("hash").size()
    occ = props["hash"].map(filings_per_hash)
    amend = versions[versions["version_no"] > 1]
    prev = versions.set_index(["chain_id", "version_no"])["version_id"]
    hashes_of = props.groupby("version_id")["hash"].apply(set)
    reuse = [
        len(hashes_of[r.version_id] & hashes_of[prev[(r.chain_id, r.version_no - 1)]]) / len(hashes_of[r.version_id])
        for r in amend.itertuples()
    ]
    stats = {
        "filings": len(versions),
        "companies": int(versions["cik"].nunique()),
        "forms": versions["form"].value_counts().to_dict(),
        "chains": int(len(chains)),
        "chains_with_revisions": int((chains > 1).sum()),
        "max_versions_in_chain": int(chains.max()),
        "propositions_total": len(props),
        "unique_propositions": int(props["hash"].nunique()),
        "share_occurrences_in_10plus_filings": round(float((occ >= 10).mean()), 4),
        "share_unique_in_single_filing": round(float((filings_per_hash == 1).mean()), 4),
        "amendment_reuse_of_parent_mean": round(float(np.mean(reuse)), 4) if reuse else None,
        "amendment_reuse_of_parent_median": round(float(np.median(reuse)), 4) if reuse else None,
        "mean_props_per_filing": round(float(versions["n_props"].mean()), 1),
        "median_props_per_filing": float(versions["n_props"].median()),
        "first_acceptance": pd.to_datetime(versions["accepted_ts"].min(), unit="s").isoformat(),
        "last_acceptance": pd.to_datetime(versions["accepted_ts"].max(), unit="s").isoformat(),
    }
    (OUT / "corpus_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
