import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TraceWindowTest(unittest.TestCase):
    def test_clips_overlaps_and_counts_only_complete_transfer_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.sqlite"
            with sqlite3.connect(path) as db:
                db.executescript("""
                    CREATE TABLE StringIds (id INTEGER, value TEXT);
                    INSERT INTO StringIds VALUES (1, 'kernel');
                    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, shortName INTEGER);
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (20, 40, 1), (80, 110, 1);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, copyKind INTEGER, bytes INTEGER);
                    INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (0, 25, 1, 40), (35, 55, 2, 80), (100, 110, 1, 200);
                """)
            cmd = [sys.executable, str(Path(__file__).with_name("nsys_busy.py")), str(path),
                   "0", "--copies", "--window-ns"]
            output = subprocess.check_output(cmd + ["10", "100"], text=True)
            self.assertIn("complete transfers 1, bytes 80, crossing 1", output)
            self.assertIn("(72.2%), idle 27.8%", output)
            output = subprocess.check_output(cmd + ["200", "300"], text=True)
            self.assertIn("complete transfers 0, bytes 0, crossing 0", output)
            self.assertIn("(0.0%), idle 100.0%", output)


if __name__ == "__main__":
    unittest.main()
