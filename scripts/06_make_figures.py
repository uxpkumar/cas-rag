"""Figures and tables for the Results chapter, built only from files in results/."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casrag.paths import CORPUS, DATA, RESULTS  # noqa: E402

FIG = RESULTS / "figures"
ORDER = ["B0-tiered", "B0-allhot", "B0-allcold", "B1-reindex", "B2-lazydelete", "B3-versioned"]
COLOR = {
    "B0-tiered": "#1b5e20", "B0-allhot": "#66bb6a", "B0-allcold": "#a5d6a7",
    "B1-reindex": "#c62828", "B2-lazydelete": "#ef6c00", "B3-versioned": "#1565c0",
}
MODES = ["historical_pit", "current_pit", "current_live", "stable_live", "stable_pit"]
MODE_LABEL = {
    "historical_pit": "Historical (PIT)", "current_pit": "Current (PIT)", "current_live": "Current (live)",
    "stable_live": "Stable (live)", "stable_pit": "Stable (PIT)",
}
plt.rcParams.update({"font.family": "serif", "font.size": 10, "figure.dpi": 150, "savefig.bbox": "tight"})


def systems_present() -> list[str]:
    return [s for s in ORDER if (RESULTS / f"ingest_{s}.json").exists()]


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def fig_storage(names):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for s in names:
        g = pd.read_csv(RESULTS / f"growth_{s}.csv")
        axes[0].plot(g["versions"], g["ram_bytes"] / 2**20, label=s, color=COLOR[s], marker="o", ms=3)
        axes[1].plot(g["versions"], g["hot_points"], label=s, color=COLOR[s], marker="o", ms=3)
    axes[0].set(xlabel="Filings ingested", ylabel="DRAM-resident index (MiB)")
    axes[1].set(xlabel="Filings ingested", ylabel="Points in hot index")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    save(fig, "fig_storage_growth")


def fig_tiering(names):
    if "B0-tiered" not in names:
        return
    g = pd.read_csv(RESULTS / "growth_B0-tiered.csv")
    cold_only = g["unique_vectors"] - g["hot_points"]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.stackplot(g["versions"], g["hot_points"], cold_only, labels=["Hot tier (DRAM)", "Cold tier only (SSD)"],
                 colors=["#1b5e20", "#a5d6a7"])
    ax.set(xlabel="Filings ingested", ylabel="Unique proposition vectors")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    save(fig, "fig_tier_occupancy")


def fig_embedding(names):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for s in names:
        g = pd.read_csv(RESULTS / f"growth_{s}.csv")
        axes[0].plot(g["versions"], g["embedded_units"] / 1e3, label=s, color=COLOR[s], marker="o", ms=3)
    axes[0].set(xlabel="Filings ingested", ylabel="Cumulative embeddings computed (thousands)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    ing = [json.loads((RESULTS / f"ingest_{s}.json").read_text()) for s in names]
    x = np.arange(len(names))
    embed = [i["embed_s"] for i in ing]
    other = [i["ingest_s"] - i["embed_s"] for i in ing]
    axes[1].bar(x, embed, color=[COLOR[s] for s in names], label="Embedding")
    axes[1].bar(x, other, bottom=embed, color="#9e9e9e", label="Index and bookkeeping")
    axes[1].set_xticks(x, names, rotation=30, ha="right")
    axes[1].set(ylabel="Total ingest time (s)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, axis="y")
    save(fig, "fig_ingest_cost")


def fig_latency_growth(names):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for s in names:
        g = pd.read_csv(RESULTS / f"growth_{s}.csv")
        axes[0].plot(g["versions"], g["live_p50_ms"], label=s, color=COLOR[s], marker="o", ms=3)
        if "pit_p50_ms" in g:
            axes[1].plot(g["versions"], g["pit_p50_ms"], label=s, color=COLOR[s], marker="o", ms=3)
    axes[0].set(xlabel="Filings ingested", ylabel="Median search latency (ms)", title="Live search")
    axes[1].set(xlabel="Filings ingested", title="Point-in-time search")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    save(fig, "fig_latency_growth")


def grouped_bars(summary, names, metric, ylabel, fname, modes=MODES):
    modes = [m for m in modes if m in set(summary["mode"])]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    w = 0.8 / len(names)
    for i, s in enumerate(names):
        sub = summary[summary["system"] == s].set_index("mode").reindex(modes)
        x = np.arange(len(modes)) + (i - (len(names) - 1) / 2) * w
        yerr = None
        if f"{metric}_lo" in sub:
            yerr = np.vstack([sub[metric] - sub[f"{metric}_lo"], sub[f"{metric}_hi"] - sub[metric]])
        ax.bar(x, sub[metric], w, label=s, color=COLOR[s], yerr=yerr, capsize=2, error_kw={"lw": 0.7})
    ax.set_xticks(np.arange(len(modes)), [MODE_LABEL[m] for m in modes])
    ax.set(ylabel=ylabel)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    save(fig, fname)


def fig_ragas_blindness(summary, names):
    sub = summary[summary["mode"] == "historical_pit"].set_index("system").reindex(names)
    metrics = [("hit5", "Hit@5 (version-aware)"), ("wrong_version5", "Wrong-version@5"),
               ("ragas_ctx_precision5", "RAGAS context precision"), ("ragas_ctx_recall5", "RAGAS context recall")]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    w = 0.8 / len(names)
    for i, s in enumerate(names):
        x = np.arange(len(metrics)) + (i - (len(names) - 1) / 2) * w
        ax.bar(x, [sub.loc[s, m] for m, _ in metrics], w, label=s, color=COLOR[s])
    ax.set_xticks(np.arange(len(metrics)), [lab for _, lab in metrics])
    ax.set(ylabel="Score on historical queries", ylim=(0, 1.05))
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    save(fig, "fig_ragas_vs_version_metrics")


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, float) else str(v) for v in r]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def tables(names, summary):
    parts = []
    stats = json.loads((CORPUS / "corpus_stats.json").read_text())
    qs = json.loads((DATA / "queries_summary.json").read_text())
    parts.append("## Corpus\n\n" + md_table(pd.DataFrame([{"statistic": k, "value": v} for k, v in stats.items()])))
    parts.append("## Queries\n\n" + md_table(pd.DataFrame([{"statistic": k, "value": v} for k, v in qs.items()])))

    rows = []
    for s in names:
        i = json.loads((RESULTS / f"ingest_{s}.json").read_text())
        st = i["final_storage"]
        rows.append({
            "system": s, "embedded_units": i["embedded_units"],
            "embed_share_of_units": i["embedded_units"] / i["units_seen"],
            "ingest_s": i["ingest_s"], "filings_per_s": i["versions_per_s"],
            "hot_points": st["hot_points"], "cold_points": st["cold_points"],
            "dram_MiB": st["ram_bytes"] / 2**20, "ssd_MiB": st["disk_bytes"] / 2**20,
        })
    ingest = pd.DataFrame(rows)
    ingest.to_csv(RESULTS / "table_ingest_storage.csv", index=False)
    parts.append("## Ingest and storage\n\n" + md_table(ingest, "{:.2f}"))

    q = summary[["system", "mode", "n", "hit1", "hit5", "rr", "wrong_version5", "version_confusion",
                 "invalid10", "dup10", "ragas_ctx_precision5", "ragas_ctx_recall5"]]
    q = q.assign(_o=q["system"].map(ORDER.index), _m=q["mode"].map(MODES.index)).sort_values(["_m", "_o"])
    q = q.drop(columns=["_o", "_m"])
    q.to_csv(RESULTS / "table_quality.csv", index=False)
    parts.append("## Retrieval quality by query mode\n\n" + md_table(q))

    inter = RESULTS / "latency_interleaved_summary.csv"
    if inter.exists():
        lat = pd.read_csv(inter)
        lat = lat.assign(_o=lat["system"].map(ORDER.index), _m=lat["mode"].map(MODES.index)).sort_values(["_m", "_o"])
        lat = lat.drop(columns=["_o", "_m"])
        title = "## Search latency (ms) on the final index, interleaved benchmark"
    else:
        lat = summary[["system", "mode", "lat_p50", "lat_p95", "lat_mean"]]
        title = "## Search latency (ms) on the final index"
    lat.to_csv(RESULTS / "table_latency.csv", index=False)
    parts.append(f"{title}\n\n" + md_table(lat))

    pt = RESULTS / "paired_tests.csv"
    if pt.exists():
        parts.append("## Exact McNemar tests on hit@5 (reference B0-tiered)\n\n" + md_table(pd.read_csv(pt), "{:.4g}"))
    pa = RESULTS / "placement_agreement.json"
    if pa.exists():
        parts.append("## Agreement of B0 placements with exact all-cold search\n\n```json\n" + pa.read_text() + "\n```")
    env = RESULTS / "run_env.json"
    if env.exists():
        parts.append("## Run environment\n\n```json\n" + env.read_text() + "\n```")
    (RESULTS / "tables.md").write_text("# Experiment results\n\n" + "\n\n".join(parts) + "\n")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    names = systems_present()
    summary = pd.read_csv(RESULTS / "summary_by_mode.csv")
    fig_storage(names)
    fig_tiering(names)
    fig_embedding(names)
    fig_latency_growth(names)
    grouped_bars(summary, names, "hit5", "Hit@5", "fig_hit5_by_mode")
    grouped_bars(summary, names, "wrong_version5", "Wrong-version@5", "fig_wrong_version",
                 modes=["historical_pit", "current_pit", "current_live"])
    grouped_bars(summary, names, "invalid10", "Share of top-10 not valid at query time", "fig_invalid_at_t")
    grouped_bars(summary, names, "dup10", "Duplicate share of top-10", "fig_duplicates")
    inter = RESULTS / "latency_interleaved_summary.csv"
    if inter.exists():
        lat = pd.read_csv(inter).rename(columns={"p50": "lat_p50"})
        grouped_bars(lat, names, "lat_p50", "Median latency (ms), interleaved", "fig_latency_by_mode")
    else:
        grouped_bars(summary, names, "lat_p50", "Median latency (ms)", "fig_latency_by_mode")
    fig_ragas_blindness(summary, names)
    tables(names, summary)
    print("\n".join(sorted(p.name for p in FIG.iterdir())))


if __name__ == "__main__":
    main()
