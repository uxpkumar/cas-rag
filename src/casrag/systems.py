"""Index policies compared in the study.

B0  CAS + DAG with three placements: tiered (hot DRAM + cold SSD), all-hot, all-cold
B1  Full re-index of the changed filing, latest version only
B2  Incremental diff with lazy deletion (tombstones), latest version only
B3  Versioned copies of every revision, point-in-time by timestamp metadata filter
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

DIM = 384
VEC_BYTES = DIM * 4
META_BYTES = 32  # id, timestamps and flags per stored point
FOREVER = 1e18


@dataclass
class Version:
    version_id: str
    chain_id: str
    valid_from: float
    texts: list[str]
    hashes: list[str]


@dataclass
class IngestStats:
    embedded_units: int = 0
    embed_seconds: float = 0.0
    total_seconds: float = 0.0
    units_seen: int = 0


class Embedder:
    def __init__(self, model, batch_size: int = 256):
        self.model = model
        self.batch_size = batch_size

    def __call__(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, DIM), dtype=np.float32)
        return self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)


QDRANT_URL = "http://localhost:6333"
HNSW_EF = 128

_FLOAT, _BOOL, _KEYWORD = (
    models.PayloadSchemaType.FLOAT,
    models.PayloadSchemaType.BOOL,
    models.PayloadSchemaType.KEYWORD,
)


class HotIndex:
    """Qdrant collection with vectors and HNSW graph held in RAM (Qdrant server, gRPC)."""

    def __init__(self, name: str, indexed: dict | None = None):
        self.client = QdrantClient(url=QDRANT_URL, prefer_grpc=True, timeout=120)
        self.name = name
        if self.client.collection_exists(name):
            self.client.delete_collection(name)
        self.client.create_collection(
            name,
            vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE, on_disk=False),
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100, on_disk=False),
        )
        for field_name, schema in (indexed or {}).items():
            self.client.create_payload_index(name, field_name=field_name, field_schema=schema, wait=True)
        self.count = 0
        self.params = models.SearchParams(hnsw_ef=HNSW_EF)

    def wait_indexed(self, timeout: float = 600) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout:
            info = self.client.get_collection(self.name)
            if info.status == models.CollectionStatus.GREEN:
                return
            time.sleep(0.5)

    def drop(self) -> None:
        self.client.delete_collection(self.name)

    def upsert(self, ids, vecs, payloads):
        if len(ids) == 0:
            return
        ids = list(map(int, ids))
        for s in range(0, len(ids), 1024):
            self.client.upsert(
                self.name,
                points=models.Batch(
                    ids=ids[s : s + 1024], vectors=vecs[s : s + 1024].tolist(), payloads=payloads[s : s + 1024]
                ),
                wait=True,
            )
        self.count += len(ids)

    def delete(self, ids):
        if ids:
            self.client.delete(self.name, points_selector=models.PointIdsList(points=list(map(int, ids))))
            self.count -= len(ids)

    def set_payload(self, payload: dict, ids=None, flt=None):
        selector = models.PointIdsList(points=list(map(int, ids))) if ids is not None else models.FilterSelector(filter=flt)
        self.client.set_payload(self.name, payload=payload, points=selector, wait=True)

    def vectors(self, ids) -> np.ndarray:
        recs = self.client.retrieve(self.name, ids=list(map(int, ids)), with_vectors=True)
        by_id = {r.id: r.vector for r in recs}
        return np.asarray([by_id[int(i)] for i in ids], dtype=np.float32)

    def search(self, qvec: np.ndarray, k: int, flt=None):
        res = self.client.query_points(
            self.name, query=qvec.tolist(), limit=k, query_filter=flt, with_payload=True,
            search_params=self.params,
        ).points
        return [(p.id, p.score, p.payload) for p in res]


class ColdStore:
    """Append-only SSD tier: float32 vector file + SQLite DAG + audit records."""

    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        self.vec_path = root / "cold_vectors.f32"
        self.vec_path.write_bytes(b"")
        self.rows = 0
        self._mm = None
        self.db = sqlite3.connect(root / "dag.sqlite")
        self.db.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE versions(version_id TEXT PRIMARY KEY, chain_id TEXT, parent TEXT,
                                  valid_from REAL, valid_to REAL);
            CREATE INDEX ix_v_time ON versions(valid_from, valid_to);
            CREATE TABLE membership(version_id TEXT, pid INTEGER);
            CREATE INDEX ix_m_v ON membership(version_id);
            CREATE TABLE cold(pid INTEGER PRIMARY KEY, row INTEGER, hash TEXT, text TEXT);
            """
        )

    def append(self, pids, hashes, texts, vecs: np.ndarray):
        if len(pids) == 0:
            return
        with open(self.vec_path, "ab") as f:
            f.write(np.ascontiguousarray(vecs, dtype=np.float32).tobytes())
        self.db.executemany(
            "INSERT INTO cold VALUES (?,?,?,?)",
            [(int(p), self.rows + i, h, t) for i, (p, h, t) in enumerate(zip(pids, hashes, texts))],
        )
        self.rows += len(pids)
        self._mm = None

    def matrix(self) -> np.ndarray:
        if self._mm is None and self.rows:
            self._mm = np.memmap(self.vec_path, dtype=np.float32, mode="r", shape=(self.rows, DIM))
        return self._mm

    def disk_bytes(self) -> int:
        self.db.commit()
        return sum(p.stat().st_size for p in self.root.iterdir() if p.is_file())


class System:
    name = "base"
    supports_history = False

    def __init__(self, embed: Embedder):
        self.embed = embed
        self.stats = IngestStats()

    def ingest(self, v: Version) -> None:
        raise NotImplementedError

    def search(self, qvec: np.ndarray, k: int, t: float | None = None) -> list[str]:
        raise NotImplementedError

    def storage(self) -> dict:
        raise NotImplementedError

    def close(self) -> None:
        hot = getattr(self, "hot", None)
        if hot is not None:
            hot.drop()

    def _embed(self, texts: list[str]) -> np.ndarray:
        t0 = time.perf_counter()
        out = self.embed(texts)
        self.stats.embed_seconds += time.perf_counter() - t0
        self.stats.embedded_units += len(texts)
        return out


# ---------------------------------------------------------------------------
# B0: content-addressable registry + DAG, three placement policies
# ---------------------------------------------------------------------------


class CASSystem(System):
    supports_history = True

    def __init__(self, embed: Embedder, workdir: Path, placement: str = "tiered"):
        super().__init__(embed)
        assert placement in ("tiered", "allhot", "allcold")
        self.placement = placement
        self.name = {"tiered": "B0-tiered", "allhot": "B0-allhot", "allcold": "B0-allcold"}[placement]
        self.registry: dict[str, int] = {}
        self.hashes: list[str] = []
        self.texts: list[str] = []
        self.heads_of: dict[int, set[str]] = {}  # pid -> head versions containing it
        self.head_from: dict[str, float] = {}  # head version -> valid_from
        self.chain_head: dict[str, str] = {}
        self.version_pids: dict[str, list[int]] = {}
        self.in_hot: set[int] = set()
        self.hot_min: dict[int, float] = {}  # min_head_from currently stored in the hot payload
        self.payload_updates = 0
        self.cold_row: dict[int, int] = {}
        self.hot = HotIndex(self.name, {"min_head_from": _FLOAT}) if placement != "allcold" else None
        self.cold = ColdStore(workdir / self.name)
        # all-cold keeps every vector on the SSD tier with an in-RAM head mask
        self.min_head = np.zeros(0, dtype=np.float64)

    def _min_head_from(self, pid: int) -> float:
        heads = self.heads_of.get(pid)
        return min(self.head_from[h] for h in heads) if heads else FOREVER

    def ingest(self, v: Version) -> None:
        t0 = time.perf_counter()
        self.stats.units_seen += len(v.texts)
        new_idx, pids = [], []
        for i, h in enumerate(v.hashes):
            pid = self.registry.get(h)
            if pid is None:
                pid = len(self.hashes)
                self.registry[h] = pid
                self.hashes.append(h)
                self.texts.append(v.texts[i])
                new_idx.append(i)
            pids.append(pid)
        pids_unique = list(dict.fromkeys(pids))
        new_pids = [pids[i] for i in new_idx]
        vecs = self._embed([v.texts[i] for i in new_idx])

        parent = self.chain_head.get(v.chain_id)
        self.cold.db.execute(
            "INSERT INTO versions VALUES (?,?,?,?,?)", (v.version_id, v.chain_id, parent, v.valid_from, FOREVER)
        )
        self.cold.db.executemany(
            "INSERT INTO membership VALUES (?,?)", [(v.version_id, int(p)) for p in pids_unique]
        )
        self.version_pids[v.version_id] = pids_unique
        self.head_from[v.version_id] = v.valid_from
        self.chain_head[v.chain_id] = v.version_id

        touched = set()
        for p in pids_unique:
            self.heads_of.setdefault(p, set()).add(v.version_id)
            touched.add(p)

        if self.placement == "allcold":
            start = self.cold.rows
            self.cold.append(new_pids, [self.hashes[p] for p in new_pids], [self.texts[p] for p in new_pids], vecs)
            for j, p in enumerate(new_pids):
                self.cold_row[p] = start + j
            self.min_head = np.concatenate([self.min_head, np.full(len(new_pids), FOREVER)])
        else:
            payloads = [{"min_head_from": v.valid_from} for _ in new_pids]
            self.hot.upsert(new_pids, vecs, payloads)
            self.in_hot.update(new_pids)
            self.hot_min.update((p, v.valid_from) for p in new_pids)
            # a cold-only proposition that reappears in a live version is promoted back to DRAM
            promote = [p for p in pids_unique if p not in self.in_hot]
            if promote:
                rows = np.fromiter((self.cold_row[p] for p in promote), dtype=np.int64)
                self.hot.upsert(promote, np.asarray(self.cold.matrix()[rows]), [{"min_head_from": v.valid_from} for _ in promote])
                self.in_hot.update(promote)
                self.hot_min.update((p, v.valid_from) for p in promote)

        if parent is not None:
            self.cold.db.execute("UPDATE versions SET valid_to=? WHERE version_id=?", (v.valid_from, parent))
            del self.head_from[parent]
            evict = []
            for p in self.version_pids[parent]:
                heads = self.heads_of[p]
                heads.discard(parent)
                touched.add(p)
                if not heads and self.placement == "tiered" and p in self.in_hot:
                    evict.append(p)
            if evict:
                to_write = [p for p in evict if p not in self.cold_row]
                if to_write:
                    vecs_ev = self.hot.vectors(to_write)
                    start = self.cold.rows
                    self.cold.append(to_write, [self.hashes[p] for p in to_write], [self.texts[p] for p in to_write], vecs_ev)
                    for j, p in enumerate(to_write):
                        self.cold_row[p] = start + j
                self.hot.delete(evict)
                self.in_hot.difference_update(evict)
                for p in evict:
                    self.hot_min.pop(p, None)

        # refresh the min-head timestamp used by point-in-time filters
        if self.placement == "allcold":
            for p in touched:
                self.min_head[self.cold_row[p]] = self._min_head_from(p)
        else:
            groups: dict[float, list[int]] = {}
            for p in touched:
                if p in self.in_hot:
                    val = self._min_head_from(p)
                    if self.hot_min.get(p) != val:
                        groups.setdefault(val, []).append(p)
                        self.hot_min[p] = val
            self.payload_updates += sum(map(len, groups.values()))
            for val, ids in groups.items():
                self.hot.set_payload({"min_head_from": val}, ids=ids)
        self.cold.db.commit()
        self.stats.total_seconds += time.perf_counter() - t0

    def _superseded_valid(self, t: float) -> list[int]:
        rows = self.cold.db.execute(
            "SELECT DISTINCT m.pid FROM versions v JOIN membership m ON m.version_id=v.version_id "
            "WHERE v.valid_from<=? AND v.valid_to>? AND v.valid_to<?",
            (t, t, FOREVER),
        ).fetchall()
        return [r[0] for r in rows]

    def search(self, qvec, k, t=None):
        if self.placement == "allcold":
            return self._search_allcold(qvec, k, t)
        cand: list[tuple[float, int]] = []
        if t is None:
            flt = None
            if self.placement == "allhot":
                flt = models.Filter(must=[models.FieldCondition(key="min_head_from", range=models.Range(lt=FOREVER))])
            return [self.hashes[pid] for pid, _, _ in self.hot.search(qvec, k, flt)]
        t0 = time.perf_counter()
        old = self._superseded_valid(t)
        hot_old = [p for p in old if p in self.in_hot]
        cold_old = [p for p in old if p not in self.in_hot]
        t1 = time.perf_counter()
        should = [models.FieldCondition(key="min_head_from", range=models.Range(lte=t))]
        if hot_old:
            should.append(models.HasIdCondition(has_id=hot_old))
        for pid, score, _ in self.hot.search(qvec, k, models.Filter(should=should)):
            cand.append((score, pid))
        t2 = time.perf_counter()
        if cold_old:
            rows = np.fromiter((self.cold_row[p] for p in cold_old), dtype=np.int64)
            scores = np.asarray(self.cold.matrix()[rows]) @ qvec
            for j in np.argsort(-scores)[:k]:
                cand.append((float(scores[j]), cold_old[j]))
        t3 = time.perf_counter()
        self.last_breakdown = {"dag_ms": (t1 - t0) * 1e3, "hot_ms": (t2 - t1) * 1e3, "cold_ms": (t3 - t2) * 1e3,
                               "hot_old": len(hot_old), "cold_old": len(cold_old)}
        best = sorted(cand, reverse=True)
        out, seen = [], set()
        for _, p in best:
            if p not in seen:
                seen.add(p)
                out.append(self.hashes[p])
            if len(out) == k:
                break
        return out

    def _search_allcold(self, qvec, k, t):
        mat = self.cold.matrix()
        if mat is None:
            return []
        n = self.cold.rows
        if t is None:
            mask = self.min_head[:n] < FOREVER
        else:
            mask = self.min_head[:n] <= t
            old = self._superseded_valid(t)
            if old:
                mask = mask.copy()
                mask[[self.cold_row[p] for p in old]] = True
        rows = np.nonzero(mask)[0]
        scores = np.asarray(mat[rows]) @ qvec
        top = rows[np.argsort(-scores)[:k]]
        row_to_pid = self._row_to_pid()
        return [self.hashes[row_to_pid[r]] for r in top]

    def _row_to_pid(self):
        if getattr(self, "_r2p_n", -1) != self.cold.rows:
            arr = np.empty(self.cold.rows, dtype=np.int64)
            for p, r in self.cold_row.items():
                arr[r] = p
            self._r2p, self._r2p_n = arr, self.cold.rows
        return self._r2p

    def storage(self) -> dict:
        hot_n = len(self.in_hot) if self.hot else 0
        hot_text = sum(len(self.texts[p].encode()) for p in self.in_hot) if self.hot else 0
        return {
            "unique_vectors": len(self.hashes),
            "hot_points": hot_n,
            "cold_points": self.cold.rows,
            "ram_bytes": hot_n * (VEC_BYTES + META_BYTES) + hot_text + len(self.registry) * 72,
            "disk_bytes": self.cold.disk_bytes(),
            "payload_updates": self.payload_updates,
        }


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


class _QdrantBaseline(System):
    indexed: dict = {}

    def __init__(self, embed: Embedder):
        super().__init__(embed)
        self.hot = HotIndex(self.name, self.indexed)
        self.next_id = 0
        self.text_len: dict[int, int] = {}
        self.hash_of: dict[int, str] = {}

    def _insert(self, texts, hashes, payload_extra) -> list[int]:
        vecs = self._embed(texts)
        ids = list(range(self.next_id, self.next_id + len(texts)))
        self.next_id += len(texts)
        payloads = [dict(payload_extra, hash=h) for h in hashes]
        self.hot.upsert(ids, vecs, payloads)
        for i, h, tx in zip(ids, hashes, texts):
            self.hash_of[i] = h
            self.text_len[i] = len(tx.encode())
        return ids

    def _drop(self, ids) -> None:
        self.hot.delete(ids)
        for i in ids:
            self.hash_of.pop(i, None)
            self.text_len.pop(i, None)

    def storage(self) -> dict:
        n = self.hot.count
        return {
            "unique_vectors": len(set(self.hash_of.values())),
            "hot_points": n,
            "cold_points": 0,
            "ram_bytes": n * (VEC_BYTES + META_BYTES) + sum(self.text_len.values()),
            "disk_bytes": 0,
        }


class FullReindex(_QdrantBaseline):
    name = "B1-reindex"

    def __init__(self, embed):
        super().__init__(embed)
        self.chain_ids: dict[str, list[int]] = {}

    def ingest(self, v: Version) -> None:
        t0 = time.perf_counter()
        self.stats.units_seen += len(v.texts)
        old = self.chain_ids.pop(v.chain_id, [])
        if old:
            self._drop(old)
        self.chain_ids[v.chain_id] = self._insert(v.texts, v.hashes, {"chain": v.chain_id})
        self.stats.total_seconds += time.perf_counter() - t0

    def search(self, qvec, k, t=None):
        return [p["hash"] for _, _, p in self.hot.search(qvec, k)]


class LazyDelete(_QdrantBaseline):
    name = "B2-lazydelete"
    indexed = {"deleted": _BOOL}

    def __init__(self, embed):
        super().__init__(embed)
        self.chain_live: dict[str, dict[str, int]] = {}
        self.tombstones = 0

    def ingest(self, v: Version) -> None:
        t0 = time.perf_counter()
        self.stats.units_seen += len(v.texts)
        live = self.chain_live.get(v.chain_id, {})
        new_hashes = dict.fromkeys(v.hashes)
        removed = [pid for h, pid in live.items() if h not in new_hashes]
        if removed:
            self.hot.set_payload({"deleted": True}, ids=removed)
            self.tombstones += len(removed)
        keep = {h: pid for h, pid in live.items() if h in new_hashes}
        add_idx, seen = [], set(keep)
        for i, h in enumerate(v.hashes):
            if h not in seen:
                seen.add(h)
                add_idx.append(i)
        ids = self._insert([v.texts[i] for i in add_idx], [v.hashes[i] for i in add_idx], {"deleted": False})
        keep.update({v.hashes[i]: pid for i, pid in zip(add_idx, ids)})
        self.chain_live[v.chain_id] = keep
        self.stats.total_seconds += time.perf_counter() - t0

    def search(self, qvec, k, t=None):
        flt = models.Filter(must=[models.FieldCondition(key="deleted", match=models.MatchValue(value=False))])
        return [p["hash"] for _, _, p in self.hot.search(qvec, k, flt)]

    def storage(self) -> dict:
        s = super().storage()
        s["tombstones"] = self.tombstones
        return s


class VersionedCopies(_QdrantBaseline):
    name = "B3-versioned"
    supports_history = True
    indexed = {"version": _KEYWORD, "valid_from": _FLOAT, "valid_to": _FLOAT}

    def __init__(self, embed):
        super().__init__(embed)
        self.chain_head: dict[str, str] = {}

    def ingest(self, v: Version) -> None:
        t0 = time.perf_counter()
        self.stats.units_seen += len(v.texts)
        parent = self.chain_head.get(v.chain_id)
        if parent is not None:
            flt = models.Filter(must=[models.FieldCondition(key="version", match=models.MatchValue(value=parent))])
            self.hot.set_payload({"valid_to": v.valid_from}, flt=flt)
        self._insert(
            v.texts,
            v.hashes,
            {"version": v.version_id, "chain": v.chain_id, "valid_from": v.valid_from, "valid_to": FOREVER},
        )
        self.chain_head[v.chain_id] = v.version_id
        self.stats.total_seconds += time.perf_counter() - t0

    def search(self, qvec, k, t=None):
        if t is None:
            flt = models.Filter(must=[models.FieldCondition(key="valid_to", range=models.Range(gte=FOREVER))])
        else:
            flt = models.Filter(
                must=[
                    models.FieldCondition(key="valid_from", range=models.Range(lte=t)),
                    models.FieldCondition(key="valid_to", range=models.Range(gt=t)),
                ]
            )
        return [p["hash"] for _, _, p in self.hot.search(qvec, k, flt)]
