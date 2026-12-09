"""Replay the filing stream through every index policy and record what each returns.

For each system the versions are ingested in EDGAR acceptance order. Storage and
search latency are sampled at regular points of the stream; after the stream
ends every evaluation query is issued and the top-k proposition hashes are saved
for scoring by 05_evaluate.py.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casrag.systems import (  # noqa: E402
    CASSystem,
    Embedder,
    FullReindex,
    LazyDelete,
    Version,
    VersionedCopies,
)
from casrag.paths import CORPUS, DATA, RESULTS  # noqa: E402

MODEL = "BAAI/bge-small-en-v1.5"
K = 10
SNAPSHOTS = 20
PROBE_QUERIES = 50
WARMUP = 20

SYSTEMS = {
    "B0-tiered": lambda e, w: CASSystem(e, w, "tiered"),
    "B0-allhot": lambda e, w: CASSystem(e, w, "allhot"),
    "B0-allcold": lambda e, w: CASSystem(e, w, "allcold"),
    "B1-reindex": lambda e, w: FullReindex(e),
    "B2-lazydelete": lambda e, w: LazyDelete(e),
    "B3-versioned": lambda e, w: VersionedCopies(e),
}


def load_stream(limit: int | None) -> list[Version]:
    versions = pd.read_parquet(CORPUS / "versions.parquet").sort_values("valid_from")
    props = pd.read_parquet(CORPUS / "props.parquet").sort_values(["version_id", "idx"])
    grouped = props.groupby("version_id")
    stream = []
    for r in versions.itertuples():
        g = grouped.get_group(r.version_id)
        stream.append(Version(r.version_id, r.chain_id, float(r.valid_from), g["text"].tolist(), g["hash"].tolist()))
    return stream[:limit] if limit else stream


def eval_plan(queries: pd.DataFrame) -> list[tuple[int, str, float | None]]:
    plan = []
    for qid, r in queries.iterrows():
        if r.kind == "historical":
            plan.append((qid, "historical_pit", r.t))
        elif r.kind == "current":
            plan.append((qid, "current_pit", r.t))
            if bool(r.target_is_head):
                plan.append((qid, "current_live", None))
        else:
            plan.append((qid, "stable_live", None))
            plan.append((qid, "stable_pit", r.t))
    return plan


def timed_search(system, qvec, t):
    t0 = time.perf_counter()
    out = system.search(qvec, K, t)
    return out, (time.perf_counter() - t0) * 1000


def probe_latency(system, probe_vecs, t_low, t_high, rng) -> dict:
    live, pit = [], []
    for q in probe_vecs:
        live.append(timed_search(system, q, None)[1])
        if system.supports_history:
            pit.append(timed_search(system, q, rng.uniform(t_low, t_high))[1])
    out = {"live_p50_ms": float(np.median(live)), "live_p95_ms": float(np.percentile(live, 95))}
    if pit:
        out.update(pit_p50_ms=float(np.median(pit)), pit_p95_ms=float(np.percentile(pit, 95)))
    return out


def run_system(name, embed, stream, qvecs, plan, probe_idx) -> None:
    work = RESULTS / "work"
    shutil.rmtree(work / name, ignore_errors=True)
    system = SYSTEMS[name](embed, work)
    rng = random.Random(3)
    t_first = stream[0].valid_from
    marks = set(np.linspace(0, len(stream) - 1, SNAPSHOTS + 1).astype(int)[1:])
    growth, index_wait = [], 0.0

    wall0 = time.perf_counter()
    for i, v in enumerate(tqdm(stream, desc=name, mininterval=5)):
        system.ingest(v)
        if i in marks:
            t0 = time.perf_counter()
            if getattr(system, "hot", None) is not None:
                system.hot.wait_indexed()
            index_wait += time.perf_counter() - t0
            for q in qvecs[probe_idx[:WARMUP]]:
                system.search(q, K, None)
            row = {"versions": i + 1, "units_seen": system.stats.units_seen,
                   "embedded_units": system.stats.embedded_units,
                   "ingest_s": system.stats.total_seconds, "embed_s": system.stats.embed_seconds}
            row.update(system.storage())
            row.update(probe_latency(system, qvecs[probe_idx], t_first, v.valid_from, rng))
            growth.append(row)
    wall = time.perf_counter() - wall0

    for q in qvecs[probe_idx[:WARMUP]]:
        system.search(q, K, None)
    rows = []
    for qid, mode, t in tqdm(plan, desc=f"{name} eval", mininterval=5):
        system.last_breakdown = {}
        hashes, ms = timed_search(system, qvecs[qid], t)
        rows.append({"qid": qid, "mode": mode, "t": t, "latency_ms": ms, "top": hashes, **system.last_breakdown})

    s = system.stats
    summary = {
        "system": name,
        "versions": len(stream),
        "units_seen": s.units_seen,
        "embedded_units": s.embedded_units,
        "embed_s": s.embed_seconds,
        "ingest_s": s.total_seconds,
        "index_wait_s": index_wait,
        "wall_s": wall,
        "versions_per_s": len(stream) / s.total_seconds,
        "final_storage": system.storage(),
    }
    pd.DataFrame(rows).to_parquet(RESULTS / f"retrievals_{name}.parquet", index=False)
    pd.DataFrame(growth).to_csv(RESULTS / f"growth_{name}.csv", index=False)
    (RESULTS / f"ingest_{name}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "final_storage"}, indent=2))
    gc.collect()
    return system


def interleaved_latency(systems: dict, qvecs, plan, rounds: int) -> None:
    """Time every evaluation call on every system in rotating order so all share the same machine state."""
    names = list(systems)
    for s in systems.values():
        for q in qvecs[:WARMUP]:
            s.search(q, K, None)
    rows = []
    for rnd in range(rounds):
        for j, (qid, mode, t) in enumerate(tqdm(plan, desc=f"interleaved round {rnd + 1}", mininterval=5)):
            shift = (j + rnd) % len(names)
            for name in names[shift:] + names[:shift]:
                _, ms = timed_search(systems[name], qvecs[qid], t)
                rows.append({"system": name, "qid": qid, "mode": mode, "round": rnd, "latency_ms": ms})
    pd.DataFrame(rows).to_parquet(RESULTS / "latency_interleaved.parquet", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="*", default=list(SYSTEMS))
    ap.add_argument("--limit", type=int, default=None, help="ingest only the first N versions (smoke test)")
    ap.add_argument("--interleaved-rounds", type=int, default=3)
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(MODEL, device=device)
    embed = Embedder(model)
    stream = load_stream(args.limit)
    queries = pd.read_parquet(DATA / "queries.parquet")
    qvecs = embed(queries["query"].tolist())
    plan = eval_plan(queries)
    stable = queries.index[queries["kind"] == "stable"].to_numpy()
    probe_idx = np.random.default_rng(5).choice(stable, size=min(PROBE_QUERIES, len(stable)), replace=False)

    env = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "os": platform.platform(),
        "torch": torch.__version__,
        "embed_device": device,
        "model": MODEL,
        "k": K,
        "versions": len(stream),
        "queries": len(queries),
        "eval_calls_per_system": len(plan),
    }
    (RESULTS / "run_env.json").write_text(json.dumps(env, indent=2))
    built = {name: run_system(name, embed, stream, qvecs, plan, probe_idx) for name in args.systems}
    if args.interleaved_rounds:
        interleaved_latency(built, qvecs, plan, args.interleaved_rounds)
    for s in built.values():
        s.close()


if __name__ == "__main__":
    main()
