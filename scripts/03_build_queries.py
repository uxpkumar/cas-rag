"""Build the evaluation query set from real amendment edits.

Version-sensitive queries: for consecutive versions (v_i, v_j) of one chain, a
proposition a that exists only in v_i is matched to its edited counterpart b
that exists only in v_j. The query keeps the words a and b share, so it is
equally close to both texts; only the index policy can pick the right version.
Each pair yields a historical query (time inside v_i, target a) and a current
query (time inside v_j, target b).

Stable queries: propositions from single-version filings, with 30% of words
dropped, used for live-search latency and general retrieval quality.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casrag.paths import CORPUS, DATA  # noqa: E402
from casrag.text import normalise  # noqa: E402

OUT = DATA / "queries.parquet"
MIN_SHARED_WORDS = 5
MAX_PAIRS_PER_CHAIN = 5
RATIO_RANGE = (60, 99.5)
N_STABLE = 400

_TOKEN = re.compile(r"\S+")


def shared_query(a: str, b: str) -> str:
    bag = Counter(normalise(w) for w in _TOKEN.findall(b))
    out = []
    for w in _TOKEN.findall(a):
        key = normalise(w)
        if bag[key] > 0:
            bag[key] -= 1
            out.append(w)
    return " ".join(out)


def main() -> None:
    rng = random.Random(7)
    versions = pd.read_parquet(CORPUS / "versions.parquet")
    props = pd.read_parquet(CORPUS / "props.parquet")
    chains_per_hash = props.merge(versions[["version_id", "chain_id"]], on="version_id").groupby("hash")["chain_id"].nunique()
    unique_to_chain = set(chains_per_hash[chains_per_hash == 1].index)
    text_of = dict(zip(props["hash"], props["text"]))
    hashes_of = props.groupby("version_id")["hash"].apply(lambda s: list(dict.fromkeys(s))).to_dict()

    rows = []
    multi = versions.groupby("chain_id").filter(lambda g: len(g) > 1).sort_values(["chain_id", "version_no"])
    for chain_id, g in multi.groupby("chain_id"):
        g = g.reset_index(drop=True)
        for i in range(len(g) - 1):
            vi, vj = g.iloc[i], g.iloc[i + 1]
            hi, hj = hashes_of.get(vi.version_id, []), hashes_of.get(vj.version_id, [])
            only_i = [h for h in hi if h not in set(hj) and h in unique_to_chain]
            only_j = [h for h in hj if h not in set(hi) and h in unique_to_chain]
            cands = []
            for a in only_i:
                ta = text_of[a]
                if len(ta.split()) < 6:
                    continue
                for b in only_j:
                    tb = text_of[b]
                    r = fuzz.ratio(normalise(ta), normalise(tb))
                    if RATIO_RANGE[0] <= r < RATIO_RANGE[1] and len(tb.split()) >= 6:
                        cands.append((r, a, b))
            used_a, used_b, picked = set(), set(), 0
            for r, a, b in sorted(cands, reverse=True):
                if a in used_a or b in used_b:
                    continue
                q = shared_query(text_of[a], text_of[b])
                if len(q.split()) < MIN_SHARED_WORDS or normalise(q) in (normalise(text_of[a]), normalise(text_of[b])):
                    continue
                used_a.add(a)
                used_b.add(b)
                t_old = vi.valid_from + 0.5 * (vi.valid_to - vi.valid_from)
                t_new = vj.valid_from + 1.0
                pair_id = f"{chain_id}:{i}:{picked}"
                base = dict(pair_id=pair_id, chain_id=chain_id, cik=vi.cik, company=vi.company, query=q, similarity=r)
                rows.append(dict(base, kind="historical", t=t_old, target=a, counterpart=b,
                                 target_version=vi.version_id, counterpart_version=vj.version_id))
                rows.append(dict(base, kind="current", t=t_new, target=b, counterpart=a,
                                 target_version=vj.version_id, counterpart_version=vi.version_id,
                                 target_is_head=bool(vj.valid_to == float("inf"))))
                picked += 1
                if picked >= MAX_PAIRS_PER_CHAIN:
                    break

    single = versions.groupby("chain_id").filter(lambda g: len(g) == 1)
    pool = props[props["version_id"].isin(single["version_id"]) & props["hash"].isin(unique_to_chain)]
    pool = pool[pool["text"].str.split().str.len().between(10, 60)].drop_duplicates("hash")
    pool = pool.merge(versions[["version_id", "chain_id", "cik", "company", "valid_from"]], on="version_id")
    sample = pool.sample(n=min(N_STABLE, len(pool)), random_state=11)
    for r in sample.itertuples():
        words = r.text.split()
        keep = sorted(rng.sample(range(len(words)), k=max(5, int(len(words) * 0.7))))
        rows.append(dict(pair_id=f"stable:{r.hash[:12]}", chain_id=r.chain_id, cik=r.cik, company=r.company,
                         query=" ".join(words[i] for i in keep), similarity=None, kind="stable",
                         t=r.valid_from + 1.0, target=r.hash, counterpart=None,
                         target_version=r.version_id, counterpart_version=None, target_is_head=True))

    q = pd.DataFrame(rows)
    q.to_parquet(OUT, index=False)
    summary = {
        "version_pairs": int((q["kind"] == "historical").sum()),
        "chains_with_pairs": int(q.loc[q["kind"] == "historical", "chain_id"].nunique()),
        "queries_total": len(q),
        "by_kind": q["kind"].value_counts().to_dict(),
        "median_edit_similarity": float(q.loc[q["kind"] == "historical", "similarity"].median()),
    }
    (DATA / "queries_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
