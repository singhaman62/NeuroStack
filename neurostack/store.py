"""Single-process VectorCore storage: WAL + periodic atomic JSON checkpoints."""
import json
import logging
import math
import os
import re
import struct
import tempfile
import threading
from pathlib import Path
from .native import NativeIndex
from .wal import WALCorruption, WriteAheadLog, encode, sync_directory

NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
MAX_VECTORS = 100_000
MAX_DIM = 4096
CHECKPOINT_INTERVAL = 64
LOG = logging.getLogger(__name__)

def validate_vector(vector, dimension):
    if len(vector) != dimension or not all(math.isfinite(v) and abs(v) <= 3.402823466e38 for v in vector):
        raise ValueError("vector must have the collection dimension and finite float32 values")
    # Reject values that collectively underflow to zero when passed to C++.
    if not any(struct.unpack("=f", struct.pack("=f", v))[0] for v in vector):
        raise ValueError("vector must have a nonzero float32 norm")

def atomic_json(path, payload):
    fd, tmp = tempfile.mkstemp(prefix=".snapshot-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf8") as out:
            json.dump(payload, out, allow_nan=False, separators=(",", ":"))
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
        sync_directory(path.parent)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

class Collection:
    def __init__(self, path, dimension, records=None, last_seq=0):
        if type(dimension) is not int or not 1 <= dimension <= MAX_DIM:
            raise ValueError("invalid dimension")
        if type(last_seq) is not int or last_seq < 0:
            raise ValueError("invalid snapshot sequence")
        self.path = Path(path)
        self.dimension = dimension
        self.lock = threading.RLock()
        self.records = records or {}
        self.last_seq = last_seq
        self.checkpoint_seq = last_seq
        self.wal = WriteAheadLog(self.path.with_suffix(".wal"))
        self.healthy = True
        self.mutations = 0
        if last_seq and not self.wal.path.exists():
            raise WALCorruption("checkpoint WAL is missing")
        if len(self.records) > MAX_VECTORS:
            raise WALCorruption("checkpoint collection exceeds vector limit")
        for id, record in self.records.items():
            self._validate_row(id, record["vector"], record["metadata"])
        # Recover all committed changes after the checkpoint, then build one index.
        for rec in self.wal.recover(last_seq):
            try:
                self._apply_record(self.records, rec)
            except (ValueError, TypeError, KeyError) as e:
                raise WALCorruption("invalid WAL transaction payload") from e
            self.last_seq = rec["seq"]
        self.index = self.rebuild(self.records)

    def _check_healthy(self):
        if not self.healthy:
            raise RuntimeError("collection requires restart after uncertain storage failure")

    def _validate_row(self, id, vector, metadata):
        if type(id) is not int or not 0 <= id < 2**64:
            raise ValueError("id outside uint64")
        validate_vector(vector, self.dimension)
        if not isinstance(metadata, dict) or len(json.dumps(metadata, allow_nan=False)) > 16384:
            raise ValueError("metadata invalid or too large")

    def _apply_record(self, records, rec):
        if rec["op"] == "upsert":
            rows = rec["rows"]
            if not isinstance(rows, list) or not rows:
                raise ValueError("empty WAL transaction")
            # Validate whole batch and capacity before changing the dictionary.
            ids = set()
            for id, vector, metadata in rows:
                self._validate_row(id, vector, metadata)
                ids.add(id)
            if len(records) + sum(i not in records for i in ids) > MAX_VECTORS:
                raise ValueError("collection vector limit exceeded")
            for id, vector, metadata in rows:
                records[id] = {"vector": vector, "metadata": metadata}
        elif rec["op"] == "erase":
            id = rec["id"]
            if type(id) is not int or not 0 <= id < 2**64:
                raise ValueError("invalid erase id")
            if id not in records:
                raise ValueError("WAL erase references missing id")
            del records[id]
        else:
            raise ValueError("unknown WAL operation")

    def rebuild(self, records):
        index = NativeIndex(self.dimension)
        try:
            for id, record in records.items():
                validate_vector(record["vector"], self.dimension)
                index.upsert(id, record["vector"])
            return index
        except Exception:
            index.close()
            raise

    def persist(self, records):
        """Checkpoint, not the commit path. The complete WAL is retained."""
        atomic_json(self.path, {"version": 2, "dimension": self.dimension,
                    "last_seq": self.last_seq, "records": records})
        self.checkpoint_seq = self.last_seq

    def checkpoint(self):
        with self.lock:
            self._check_healthy()
            self.persist(self.records)

    def _commit(self, rec):
        # JSON round-trip detaches mutable caller input and pre-validates metadata.
        rec = json.loads(json.dumps(rec, allow_nan=False))
        encode(rec)  # enforce serialization/size limit before modifying storage
        # Stage only changed IDs, not a full O(N) dictionary copy.
        if rec["op"] == "upsert":
            ids = set()
            for id, vector, metadata in rec["rows"]:
                self._validate_row(id, vector, metadata)
                ids.add(id)
            if len(self.records) + sum(i not in self.records for i in ids) > MAX_VECTORS:
                raise ValueError("collection vector limit exceeded")
        elif rec["id"] not in self.records:
            raise ValueError("vector does not exist")
        # This is the durability point: write + flush + fsync BEFORE applying.
        try:
            self.wal.append(rec)
        except Exception:
            # The outcome may be uncertain (e.g. failed fsync after complete write).
            # Do not serve stale state or append another transaction with same seq.
            self.healthy = False
            raise
        try:
            self._apply_record(self.records, rec)
            self.last_seq = rec["seq"]
            try:
                if rec["op"] == "upsert":
                    for id, vector, _ in rec["rows"]:
                        self.index.upsert(id, vector)
                    self.mutations += len(rec["rows"])
                else:
                    self.index.erase(rec["id"])
                    self.mutations += 1
            except Exception:
                # WAL is already committed. Rebuild the committed native state.
                replacement = self.rebuild(self.records)
                self.index.close()
                self.index = replacement
                self.mutations = 0
        except Exception:
            self.healthy = False
            raise
        # Checkpoint failure cannot undo an acknowledged WAL commit.
        if self.last_seq - self.checkpoint_seq >= CHECKPOINT_INTERVAL:
            try:
                self.persist(self.records)
            except OSError:
                LOG.warning("checkpoint failed for %s; WAL retained", self.path.name)
        self._compact()

    def upsert_many(self, rows):
        with self.lock:
            self._check_healthy()
            rows = list(rows)
            if not rows:
                return
            self._commit({"seq": self.last_seq + 1, "op": "upsert", "rows": rows})

    def _compact(self):
        if self.mutations > max(1024, 2 * len(self.records)):
            try:
                replacement = self.rebuild(self.records)
            except Exception:
                return
            self.index.close()
            self.index = replacement
            self.mutations = 0

    def erase(self, id):
        with self.lock:
            self._check_healthy()
            if id not in self.records:
                return False
            self._commit({"seq": self.last_seq + 1, "op": "erase", "id": id})
            return True

    def search(self, query, k, algorithm, ef):
        validate_vector(query, self.dimension)
        with self.lock:
            self._check_healthy()
            hits = self.index.search(query, k, algorithm == "hnsw", ef)
            for h in hits:
                h["metadata"] = self.records[h["id"]]["metadata"]
            return hits

    def info(self):
        with self.lock:
            self._check_healthy()
            return {"name": self.path.stem, "dimension": self.dimension, "count": len(self.records),
                    "metric": "cosine", "storage": "wal", "last_seq": self.last_seq,
                    "checkpoint_seq": self.checkpoint_seq}

class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.collections = {}
        for wal in self.path.glob("*.wal"):
            if not wal.with_suffix(".json").is_file():
                raise WALCorruption(f"orphan WAL: {wal.name}")
        for p in sorted(self.path.glob("*.json")):
            if not NAME.fullmatch(p.stem):
                raise ValueError("invalid collection filename")
            d = json.loads(p.read_text(encoding="utf8"))
            if d["version"] not in (1, 2):
                raise ValueError("unsupported snapshot")
            seq = 0 if d["version"] == 1 else d["last_seq"]
            self.collections[p.stem] = Collection(p, d["dimension"],
                                  {int(k): v for k, v in d["records"].items()}, seq)

    def create(self, name, dimension):
        if not NAME.fullmatch(name):
            raise ValueError("invalid collection name")
        with self.lock:
            if name in self.collections:
                raise KeyError("collection exists")
            if len(self.collections) >= 100:
                raise ValueError("collection limit exceeded")
            col = Collection(self.path / (name + ".json"), dimension)
            col.persist({})
            self.collections[name] = col
            return col

    def get(self, name):
        with self.lock:
            return self.collections[name]

    def list(self):
        with self.lock:
            return [c.info() for c in self.collections.values()]
