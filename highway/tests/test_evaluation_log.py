import csv
import tempfile
import unittest
from pathlib import Path

from evaluation import append_to_log, log_fields


class FakeResult:
    def as_log_fields(self):
        return {"crash_rate": 0.5}


class TrackColumnTests(unittest.TestCase):
    def test_old_log_gets_a_track_column_and_keeps_its_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "log.csv"
            old_fields = [field for field in log_fields(["crash_rate"]) if field != "track"]
            with open(log_path, "w", newline="") as log_file:
                writer = csv.DictWriter(log_file, fieldnames=old_fields)
                writer.writeheader()
                writer.writerow({"snapshot": "old_run", "steps_k": 3011, "det_crash_rate": 0.1})

            append_to_log(
                "new_run", 4_014_000, FakeResult(), FakeResult(),
                log_path=log_path, result_fields=["crash_rate"], track="monza",
            )

            with open(log_path, newline="") as log_file:
                reader = csv.DictReader(log_file)
                rows = list(reader)
            self.assertEqual(reader.fieldnames, log_fields(["crash_rate"]))
            self.assertEqual(
                [(row["snapshot"], row["track"]) for row in rows],
                [("old_run", "oval"), ("new_run", "monza")],
            )
            self.assertEqual(rows[0]["det_crash_rate"], "0.1")


if __name__ == "__main__":
    unittest.main()
