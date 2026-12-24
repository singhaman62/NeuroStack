"""Per-collection write-ahead log: checksummed transaction frames, prefix recovery.

Single process only. A caller serializes append/replay with the collection lock.
A fully written record may commit even when its caller never gets an ACK.
"""
from pathlib import Path
import json
import os
import struct
import zlib

MAGIC = b"NSW1"
HEADER = struct.Struct(">4sII")  # format magic, payload bytes, CRC32
MAX_FRAME = 16 * 1024 * 1024

class WALCorruption(RuntimeError):
    """Complete but invalid WAL data must not be silently discarded."""

def sync_directory(path: Path):
    """Best-effort directory metadata sync; not supported on Windows."""
    if os.name == "nt":
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass

def encode(record):
    payload = json.dumps(record, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if not 0 < len(payload) <= MAX_FRAME:
        raise ValueError("WAL transaction exceeds frame limit")
    return HEADER.pack(MAGIC, len(payload), zlib.crc32(payload) & 0xffffffff) + payload

class WriteAheadLog:
    def __init__(self, path):
        self.path = Path(path)

    def append(self, record):
        frame = encode(record)
        new = not self.path.exists()
        # O_APPEND and a per-collection lock ensure no interlaced frames.
        with self.path.open("ab") as out:
            written = out.write(frame)
            if written != len(frame):
                raise OSError("short WAL write")
            out.flush()
            os.fsync(out.fileno())
        if new:
            sync_directory(self.path.parent)

    def recover(self, after_seq):
        """Yield full valid transactions newer than the checkpoint.

        Incomplete final header/body is a torn tail and can be truncated. Invalid
        magic, checksum, record shape or sequence is corruption, not a torn tail.
        The complete log is retained (including checkpointed transactions).
        """
        if not self.path.exists():
            return
        last = 0
        with self.path.open("r+b") as f:
            while True:
                offset = f.tell()
                header = f.read(HEADER.size)
                if not header:
                    break
                if len(header) < HEADER.size:
                    f.seek(offset); f.truncate(); f.flush(); os.fsync(f.fileno())
                    break
                magic, size, checksum = HEADER.unpack(header)
                if magic != MAGIC or not 0 < size <= MAX_FRAME:
                    raise WALCorruption(f"invalid WAL frame header at {offset}")
                body = f.read(size)
                if len(body) < size:
                    f.seek(offset); f.truncate(); f.flush(); os.fsync(f.fileno())
                    break
                if zlib.crc32(body) & 0xffffffff != checksum:
                    raise WALCorruption(f"WAL checksum mismatch at {offset}")
                try:
                    rec = json.loads(body)
                    seq = rec["seq"]
                    if type(seq) is not int or seq != last + 1 or rec.get("op") not in ("upsert", "erase"):
                        raise ValueError("invalid transaction sequence or operation")
                except (ValueError, TypeError, KeyError, AttributeError) as e:
                    raise WALCorruption(f"invalid WAL record at {offset}") from e
                last = seq
                if seq > after_seq:
                    yield rec
        if after_seq > last:
            # This implementation never rotates logs. A checkpoint ahead of its
            # existing log means external modification or unexplained data loss.
            raise WALCorruption("checkpoint sequence is ahead of WAL")
