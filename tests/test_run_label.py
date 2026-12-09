import shutil
import tempfile
import time
import unittest
from pathlib import Path

from train_agent_parallel import find_source_snapshot, run_label


class RunLabelTests(unittest.TestCase):
    def test_label_lists_the_whole_setup_in_a_fixed_order(self):
        self.assertEqual(
            run_label(5e-5, gamma=0.99, crash_penalty=100, off_track_penalty=100, track="mixed", max_range=150),
            "r150_p100_lr5e-5",
        )

    def test_differing_penalties_gamma_and_single_track_are_shown(self):
        self.assertEqual(
            run_label(2.5e-4, gamma=0.995, crash_penalty=50, off_track_penalty=100, track="spa", max_range=150),
            "r150_c50_o100_lr2.5e-4_g0.995_spa",
        )


class SourceSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)
        self.model = self.dir / "agent"

    def write(self, name, content):
        (self.dir / name).write_bytes(content)
        time.sleep(0.01)  # distinct modification times

    def test_finds_the_labelled_snapshot_the_model_is_a_copy_of(self):
        self.write("agent_100k_old.zip", b"A")
        self.write("agent_200k_r150_p100_lr5e-5.zip", b"B")
        self.write("agent_200k.zip", b"B")  # bare backup: skipped
        self.write("agent.zip", b"B")
        self.assertEqual(find_source_snapshot(self.model), "agent_200k_r150_p100_lr5e-5")

    def test_falls_back_to_the_model_name_or_new_model(self):
        self.assertEqual(find_source_snapshot(self.model), "new model")
        self.write("agent.zip", b"C")
        self.assertEqual(find_source_snapshot(self.model), "agent")


if __name__ == "__main__":
    unittest.main()
