# NeuroStack | VectorCore WAL upgrade

## Upgrade overview
The original v0.1.0 wrote a full JSON snapshot on each mutation. This upgrade
replaces the mutation persistence path with per-collection append-only,
checksummed write-ahead logs. The HTTP API, inference models, embeddings,
native C++ index and existing benchmark files are unchanged.

### Commit path
1. Lock the collection and validate the entire batch (dimensions, finite values,
   float32 norm, IDs, metadata, record limits).
2. Serialize a transaction with its consecutive sequence number. Frame:
   4-byte magic NSW1, 4-byte big-endian length, 4-byte CRC32, UTF-8 JSON payload.
3. Append the frame, flush and fsync the file before acknowledging any change.
4. Apply changes to the in-memory record map and C++ graph. If the native
   update fails, rebuild the native index from the durably committed state.
5. Return success. Every 64 transactions attempt an atomic JSON checkpoint.
   A checkpoint error does not invalidate the already-durable transaction.

The commit path does not rewrite all vectors on every insert. Checkpoints
contain the last applied sequence, allowing replay to skip already checkpointed
transactions. An error during append can leave a durable but unacknowledged
record. The collection fails closed until restart; repeating an upsert by ID
is naturally idempotent. Deletes can return 404 after a previously committed
delete. This is not a general exactly-once request protocol.

### Recovery
Load version-1 snapshots as sequence zero, or version-2 snapshots with their
last sequence. Scan the WAL in order, verify frame headers, CRC and sequence,
and apply valid transactions beyond the checkpoint. An incomplete final
header/body is truncated at a verified frame boundary. Invalid checksums,
magic, missing checkpoint logs or sequence gaps fail startup rather than silently
discarding data. Rebuild the C++ index from recovered records.

The current implementation retains the entire WAL even after checkpointing.
That is deliberate: log rotation and cross-platform directory-durability
semantics are deferred. Log growth is therefore unbounded until a future
rotation/backup protocol is implemented. Recovery scans all frames, though
only the suffix is reapplied. Single gateway process must own each directory.
This is **not** replicated storage, multi-process locking, or a guarantee
against every power-loss/filesystem scenario. File fsync and atomic snapshot
replace are used; directory metadata sync is best effort. The tests exercise
process crashes, not abrupt physical power loss.

### Existing data
The installer only updates known project source/configuration files. It keeps
a code backup and refuses unexpected source modifications. It never touches
models, venv, database directories, or benchmark results. For first upgrade,
stop the live gateway and copy the data folder(s) before running the installer.
Old version-1 snapshots remain readable and migrate lazily; the original JSON
does not get replaced until a checkpoint. Do not downgrade the code after new
WAL writes without restoring a pre-upgrade data backup: old code cannot replay
WAL and cannot read v2 snapshots. Restoring a pre-upgrade backup discards
post-upgrade mutations. Keep both checkpoint and WAL together in backups.

### Verify on Windows
Within existing project root, with server stopped:
```powershell
.\.venv\Scripts\python.exe -c "import os, runpy; dll_dir = os.add_dll_directory(r'C:\msys64\ucrt64\bin'); runpy.run_module('unittest', run_name='__main__')" discover -s tests -v
.\.venv\Scripts\python.exe -c "import os, runpy; dll_dir = os.add_dll_directory(r'C:\msys64\ucrt64\bin'); runpy.run_module('benchmarks.storage_benchmark', run_name='__main__')" --records 256 --dim 64 --out benchmarks/local_wal_results.json
```
Both tests and benchmark use temporary directories. The crash test exits a
separate child process after fsync and verifies recovery; do not kill the live
gateway to simulate a failure. If your compiler runtime DLL directory differs,
set NEUROSTACK_MINGW_BIN for the child test and update the explicit DLL directory
in the commands. Restart the server with your usual Qwen/MiniLM settings
and NEUROSTACK_THREADS=4, then verify your existing document collections.

### Validation record
20 Python tests passed in the Linux development environment, including all
11 newly added WAL tests and the modified storage failure test. Windows
execution of this upgrade remains to be confirmed. No claim of improvement
over snapshot-only persistence is made without a controlled baseline.
