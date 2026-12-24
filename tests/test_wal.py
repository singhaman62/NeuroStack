"""Recovery / corruption / migration tests using temporary directories only."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from neurostack.store import Store, CHECKPOINT_INTERVAL
from neurostack.wal import WALCorruption, encode

class WALTests(unittest.TestCase):
    def test_legacy_snapshot_migrates_without_reindexing_source_documents(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"legacy.json"
            path.write_text(json.dumps({"version":1,"dimension":2,"records":{"7":{"vector":[1,0],"metadata":{"title":"Original"}}}}))
            col=Store(d).get("legacy")
            col.upsert_many([(8,[0,1],{})])
            self.assertEqual(json.loads(path.read_text())["version"],1)
            recovered=Store(d).get("legacy")
            self.assertEqual(recovered.info()["count"],2)
            self.assertEqual(recovered.search([1,0],1,"exact",64)[0]["metadata"]["title"],"Original")
            recovered.checkpoint()
            self.assertEqual(json.loads(path.read_text())["version"],2)
            self.assertEqual(Store(d).get("legacy").info()["last_seq"],1)

    def test_replay_upsert_batch_update_and_delete(self):
        with tempfile.TemporaryDirectory() as d:
            c=Store(d).create("x",2)
            c.upsert_many([(1,[1,0],{}),(2,[0,1],{})])
            c.upsert_many([(1,[-1,0],{"version":2})])
            self.assertTrue(c.erase(2))
            recovered=Store(d).get("x")
            self.assertEqual(recovered.info()["last_seq"],3)
            self.assertEqual(recovered.info()["count"],1)
            self.assertEqual(recovered.search([-1,0],1,"exact",64)[0]["metadata"],{"version":2})

    def test_checkpoint_and_replay_suffix(self):
        with tempfile.TemporaryDirectory() as d:
            c=Store(d).create("x",2)
            for i in range(CHECKPOINT_INTERVAL):c.upsert_many([(i,[1,i+1],{})])
            self.assertEqual(c.checkpoint_seq,CHECKPOINT_INTERVAL)
            c.erase(0)
            recovered=Store(d).get("x")
            self.assertEqual(recovered.info()["count"],CHECKPOINT_INTERVAL-1)
            self.assertEqual(recovered.last_seq,CHECKPOINT_INTERVAL+1)
            self.assertEqual(recovered.checkpoint_seq,CHECKPOINT_INTERVAL)

    def test_torn_header_recovery_and_next_append(self):
        with tempfile.TemporaryDirectory() as d:
            c=Store(d).create("x",2);c.upsert_many([(1,[1,0],{})])
            good_size=c.wal.path.stat().st_size
            with c.wal.path.open("ab") as f:f.write(b"NSW")
            recovered=Store(d).get("x")
            self.assertEqual(recovered.wal.path.stat().st_size,good_size)
            recovered.upsert_many([(2,[0,1],{})])
            self.assertEqual(Store(d).get("x").info()["count"],2)

    def test_torn_payload_retains_committed_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            c=Store(d).create("x",2);c.upsert_many([(1,[1,0],{})])
            good_size=c.wal.path.stat().st_size
            frame=encode({"seq":2,"op":"upsert","rows":[[2,[0,1],{}]]})
            with c.wal.path.open("ab") as f:f.write(frame[:-5])
            recovered=Store(d).get("x")
            self.assertEqual(recovered.info()["count"],1)
            self.assertEqual(recovered.wal.path.stat().st_size,good_size)

    def test_checksum_corruption_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            c=Store(d).create("x",2);c.upsert_many([(1,[1,0],{})])
            data=bytearray(c.wal.path.read_bytes());data[-1]^=1;c.wal.path.write_bytes(data)
            with self.assertRaises(WALCorruption):Store(d)
            self.assertEqual(c.wal.path.read_bytes(),data)

    def test_sequence_gap_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            c=Store(d).create("x",2);c.wal.append({"seq":2,"op":"upsert","rows":[[1,[1,0],{}]]})
            with self.assertRaises(WALCorruption):Store(d)

    def test_invalid_batch_is_not_logged(self):
        with tempfile.TemporaryDirectory() as d:
            c=Store(d).create("x",2)
            with self.assertRaises(ValueError):c.upsert_many([(1,[1,0],{}),(2,[0,0],{})])
            self.assertFalse(c.wal.path.exists())
            self.assertEqual(c.info()["count"],0)

    def test_checkpoint_failure_does_not_undo_durable_commit(self):
        with tempfile.TemporaryDirectory() as d:
            c=Store(d).create("x",2)
            with patch("neurostack.store.CHECKPOINT_INTERVAL",1),patch.object(c,"persist",side_effect=OSError("simulated disk failure")):
                c.upsert_many([(1,[1,0],{})])
            self.assertEqual(c.info()["count"],1)
            self.assertEqual(Store(d).get("x").info()["count"],1)

    def test_process_crash_after_wal_sync_before_memory_apply(self):
        # Fault injection in a child process, never the live server.
        with tempfile.TemporaryDirectory() as d:
            child = r"""
import os,sys
if os.name=="nt":
    dll_dir=os.add_dll_directory(os.getenv("NEUROSTACK_MINGW_BIN",r"C:\msys64\ucrt64\bin"))
from neurostack.store import Store
c=Store(sys.argv[1]).create("crash",2)
c.upsert_many([(1,[1,0],{})])
# _apply_record is called only after the new WAL frame has been fsynced.
c._apply_record=lambda *args: os._exit(37)
c.upsert_many([(2,[0,1],{"committed":True})])
"""
            result=subprocess.run([sys.executable,"-c",child,d],capture_output=True,text=True)
            self.assertEqual(result.returncode,37,result.stderr)
            recovered=Store(d).get("crash")
            self.assertEqual(recovered.info()["count"],2)
            self.assertTrue(recovered.search([0,1],1,"exact",64)[0]["metadata"]["committed"])

    def test_orphan_log_is_not_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d,"x.wal").write_bytes(b"NSW")
            with self.assertRaises(WALCorruption):Store(d)

if __name__=="__main__":unittest.main()
