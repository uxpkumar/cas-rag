"""Score saved retrievals against version-aware ground truth and RAGAS non-LLM metrics."""

from __future__ import annotations

import asyncio
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import NonLLMContextPrecisionWithReference, NonLLMContextRecall
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casrag.paths import CORPUS, DATA, RESULTS  # noqa: E402

RAGAS_K = 5
BOOT = 2000
REFERENCE_SYSTEM = "B0-tiered"


def validity_oracle():
    versions = pd.read_parquet(CORPUS / "versions.parquet")
    props = pd.read_parquet(CORPUS / "props.parquet")
    span = dict(zip(versions["version_id"], zip(versions["valid_from"], versions["valid_to"])))
    intervals = defaultdict(list)
    for vid, h in props[["version_id", "hash"]].drop_duplicates().itertuples(index=False):
        intervals[h].append(span[vid])
    text_of = dict(zip(props["hash"], props["text"]))

    def valid(h: str, t: float | None) -> bool:
        if t is None or (isinstance(t, float) and math.isnan(t)):
            return any(vt == math.inf for _, vt in intervals[h])
        return any(vf <= t < vt for vf, vt in intervals[h])

    return valid, text_of


async def ragas_scores(samples: list[SingleTurnSample]) -> tuple[list[float], list[float]]:
    prec, rec = NonLLMContextPrecisionWithReference(), NonLLMContextRecall()
    out_p, out_r = [], []
    for s in range(0, len(samples), 500):
        chunk = samples[s : s + 500]
        out_p += await asyncio.gather(*(prec.single_turn_ascore(x) for x in chunk))
        out_r += await asyncio.gather(*(rec.single_turn_ascore(x) for x in chunk))
    return out_p, out_r


def score_system(name: str, queries: pd.DataFrame, valid, text_of) -> pd.DataFrame:
    df = pd.read_parquet(RESULTS / f"retrievals_{name}.parquet")
    df = df.merge(queries[["kind", "target", "counterpart", "pair_id"]], left_on="qid", right_index=True)
    recs, samples = [], []
    for r in df.itertuples():
        top = list(r.top)
        t = None if r.t is None or (isinstance(r.t, float) and math.isnan(r.t)) else float(r.t)
        rank = top.index(r.target) + 1 if r.target in top else 0
        has_cp = isinstance(r.counterpart, str)
        cp_rank = top.index(r.counterpart) + 1 if has_cp and r.counterpart in top else 0
        recs.append({
            "system": name, "qid": r.qid, "mode": r.mode, "kind": r.kind, "latency_ms": r.latency_ms,
            "hit1": rank == 1, "hit5": 0 < rank <= 5, "hit10": rank > 0,
            "rr": 1.0 / rank if rank else 0.0,
            "wrong_version5": has_cp and 0 < cp_rank <= 5,
            "version_confusion": has_cp and cp_rank > 0 and (rank == 0 or cp_rank < rank),
            "invalid10": float(np.mean([not valid(h, t) for h in top])) if top else 0.0,
            "dup10": 1 - len(set(top)) / len(top) if top else 0.0,
        })
        samples.append(SingleTurnSample(
            retrieved_contexts=[text_of[h] for h in top[:RAGAS_K]] or [""],
            reference_contexts=[text_of[r.target]],
        ))
    p, rc = asyncio.run(ragas_scores(samples))
    out = pd.DataFrame(recs)
    out["ragas_ctx_precision5"] = p
    out["ragas_ctx_recall5"] = rc
    return out


def boot_ci(x: np.ndarray, rng) -> tuple[float, float]:
    if len(x) == 0:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(x), size=(BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


METRICS = ["hit1", "hit5", "hit10", "rr", "wrong_version5", "version_confusion", "invalid10", "dup10",
           "ragas_ctx_precision5", "ragas_ctx_recall5"]


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for (system, mode), g in scores.groupby(["system", "mode"]):
        row = {"system": system, "mode": mode, "n": len(g)}
        for m in METRICS:
            x = g[m].astype(float).to_numpy()
            lo, hi = boot_ci(x, rng)
            row[m], row[m + "_lo"], row[m + "_hi"] = float(x.mean()), lo, hi
        lat = g["latency_ms"].to_numpy()
        row.update(lat_p50=float(np.median(lat)), lat_p95=float(np.percentile(lat, 95)), lat_mean=float(lat.mean()))
        rows.append(row)
    return pd.DataFrame(rows)


def paired_tests(scores: pd.DataFrame) -> pd.DataFrame:
    """Exact McNemar test on hit@5 between the reference system and every other system."""
    rows = []
    piv = scores.pivot_table(index=["mode", "qid"], columns="system", values="hit5", aggfunc="first")
    for mode in piv.index.get_level_values(0).unique():
        p = piv.loc[mode]
        if REFERENCE_SYSTEM not in p:
            continue
        for other in p.columns:
            if other == REFERENCE_SYSTEM:
                continue
            a, b = p[REFERENCE_SYSTEM].astype(bool), p[other].astype(bool)
            only_ref, only_other = int((a & ~b).sum()), int((~a & b).sum())
            n = only_ref + only_other
            pval = binomtest(only_ref, n, 0.5).pvalue if n else 1.0
            rows.append({"mode": mode, "reference": REFERENCE_SYSTEM, "other": other,
                         "ref_only_hits": only_ref, "other_only_hits": only_other, "p_value": pval})
    return pd.DataFrame(rows)


def placement_agreement(names: list[str]) -> dict:
    """Overlap of top-10 sets between B0 placements; all-cold is exact brute force."""
    b0 = [n for n in names if n.startswith("B0-")]
    if "B0-allcold" not in b0:
        return {}
    ref = pd.read_parquet(RESULTS / "retrievals_B0-allcold.parquet").set_index(["qid", "mode"])["top"]
    out = {}
    for n in b0:
        if n == "B0-allcold":
            continue
        other = pd.read_parquet(RESULTS / f"retrievals_{n}.parquet").set_index(["qid", "mode"])["top"]
        j = ref.index.intersection(other.index)
        ov = [len(set(ref[i]) & set(other[i])) / max(1, len(ref[i])) for i in j]
        out[n] = {"mean_overlap_at10": float(np.mean(ov)), "identical_sets": float(np.mean([o == 1.0 for o in ov]))}
    return out


def main() -> None:
    queries = pd.read_parquet(DATA / "queries.parquet")
    valid, text_of = validity_oracle()
    names = sorted(p.stem.removeprefix("retrievals_") for p in RESULTS.glob("retrievals_*.parquet"))
    scores = pd.concat([score_system(n, queries, valid, text_of) for n in names], ignore_index=True)
    scores.to_parquet(RESULTS / "scores.parquet", index=False)
    summary = summarise(scores)
    summary.to_csv(RESULTS / "summary_by_mode.csv", index=False)
    paired_tests(scores).to_csv(RESULTS / "paired_tests.csv", index=False)
    (RESULTS / "placement_agreement.json").write_text(json.dumps(placement_agreement(names), indent=2))
    inter = RESULTS / "latency_interleaved.parquet"
    if inter.exists():
        lat = pd.read_parquet(inter).groupby(["system", "mode"])["latency_ms"]
        lat_tab = pd.DataFrame({"n": lat.size(), "p50": lat.median(), "p95": lat.quantile(0.95),
                                "p99": lat.quantile(0.99), "mean": lat.mean()}).reset_index()
        lat_tab.to_csv(RESULTS / "latency_interleaved_summary.csv", index=False)
    cols = ["system", "mode", "n", "hit5", "rr", "wrong_version5", "invalid10", "dup10",
            "ragas_ctx_precision5", "ragas_ctx_recall5", "lat_p50", "lat_p95"]
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 3):
        print(summary[cols].to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
