# cas-rag

Research code for a tiered content-addressable vector index over a stream of amended filings.

The archive includes the public filings used in the study and the tables built from them. You can score the index from those files without downloading again.

## What you need

- Python 3.11
- [uv](https://docs.astral.sh/uv/) or pip
- A local [Qdrant](https://qdrant.tech/) server on `http://localhost:6333`, with gRPC on port 6334
- Roughly 16 GB of memory for the full experiment

The embedding model `BAAI/bge-small-en-v1.5` is downloaded from Hugging Face the first time the experiment runs.

Re-downloading filings is optional. If you do run the downloader, set a contact string first. SEC fair-access rules require a User-Agent that identifies you. Keep that string out of the repository.

```bash
export EDGAR_USER_AGENT="Your Name you@example.com"
```

## Install

```bash
uv sync
```

Start Qdrant in another terminal:

```bash
docker run --rm -p 6333:6333 -p 6334:6334 qdrant/qdrant
```

If you use pip instead of uv:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .
python -m spacy download en_core_web_sm
```

## Data included

All of these paths are relative to the `cas-rag` directory.

| Path | What it is |
|------|------------|
| `data/raw/{cik}/{accession}.html` | Primary Form 8-K and 8-K/A documents. 7,228 files, 200 companies. |
| `data/manifest.csv` | One row per filing: company, dates, items, and the path under `data/raw/`. |
| `data/download_meta.json` | Sample window, seed 42, and filing counts. |
| `data/corpus/versions.parquet` | Filing versions, chain id, and the time each version was valid. |
| `data/corpus/props.parquet` | Proposition text and content hash for each version. |
| `data/corpus/corpus_stats.json` | Corpus counts used by the study. |
| `data/queries.parquet` | Historical, current, and stable queries with the target proposition. |
| `data/queries_summary.json` | Query-set counts. |

The study window is 1 January 2023 to 30 June 2025. The sample is 200 companies that filed at least one Form 8-K/A in 2024, drawn with random seed 42.

## Run

From the `cas-rag` directory, with the included data already in place:

```bash
python scripts/04_run_experiments.py
python scripts/05_evaluate.py
python scripts/06_make_figures.py
```

Results are written under `results/`. That folder is not part of this archive.

To rebuild the corpus and queries from the included filings:

```bash
python scripts/02_build_corpus.py
python scripts/03_build_queries.py
```

To fetch the filings again instead of using `data/raw/`:

```bash
export EDGAR_USER_AGENT="Your Name you@example.com"
python scripts/01_download_edgar.py --companies 200 --seed 42
```

A short test of the index, using the included corpus and queries:

```bash
python scripts/04_run_experiments.py --limit 20 --interleaved-rounds 0 --systems B0-tiered
```

`--limit` ingests only the first N filing versions. It is a smoke test, not the full study.

## What each script does

1. `01_download_edgar.py` fetches primary 8-K and 8-K/A documents from EDGAR. It stays under 10 requests per second.
2. `02_build_corpus.py` reads `data/manifest.csv` and `data/raw/`, then writes `data/corpus/`.
3. `03_build_queries.py` reads `data/corpus/` and writes `data/queries.parquet`.
4. `04_run_experiments.py` replays the stream through B0-tiered, B0-allhot, B0-allcold, B1-reindex, B2-lazydelete, and B3-versioned.
5. `05_evaluate.py` scores saved retrievals.
6. `06_make_figures.py` writes charts under `results/figures/`.
