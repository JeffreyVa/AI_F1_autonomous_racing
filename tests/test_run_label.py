import shutil
import tempfile
import time
import unittest
from pathlib import Path

from train_agent_parallel import find_source_snapshot, run_label


class RunLabelTests(unittest.TestCase):
    def test_label_lists_the_whole_setup_in_a_fixed_order(self):
        self.assertEqual(
            run_label(5e-5, gamma=0.99, crash_penalty=100, off_track_penalty=100, track="mixed", max_range=150,
                      random_start=False),
            "r150_p100_lr5e-5",
        )

    def test_differing_penalties_gamma_and_single_track_are_shown(self):
        self.assertEqual(
            run_label(2.5e-4, gamma=0.995, crash_penalty=50, off_track_penalty=100, track="spa", max_range=150,
                      random_start=False),
            "r150_c50_o100_lr2.5e-4_g0.995_spa",
        )

    def test_throttle_noise_is_added_when_given(self):
        self.assertEqual(
            run_label(5e-5, gamma=0.99, crash_penalty=10, off_track_penalty=10, track="mixed",
                      max_range=150, throttle_noise=0.30001, random_start=False),
            "r150_p10_lr5e-5_n0.3",
        )

    def test_random_start_is_shown_before_the_track(self):
        self.assertEqual(
            run_label(3e-5, gamma=0.995, crash_penalty=10, off_track_penalty=10, track="spa",
                      max_range=150, throttle_noise=0.33, random_start=True),
            "r150_p10_lr3e-5_n0.33_g0.995_rs_spa",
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


class ThrottleNoiseTests(unittest.TestCase):
    def test_sets_throttle_noise_only(self):
        import numpy as np
        import torch
        from stable_baselines3 import PPO
        from env_config import make_env
        from train_agent_parallel import set_throttle_noise

        env = make_env(observation="rays", track="monza")
        try:
            model = PPO("MultiInputPolicy", env, device="cpu", seed=0)
            obs, _ = env.reset(seed=0)
            before_std = np.exp(model.policy.log_std.detach().numpy()).copy()
            before_action, _ = model.predict(obs, deterministic=True)
            set_throttle_noise(model, 0.3)
            after_std = np.exp(model.policy.log_std.detach().numpy())
            after_action, _ = model.predict(obs, deterministic=True)
            self.assertAlmostEqual(float(after_std[0]), 0.3, places=5)
            self.assertAlmostEqual(float(after_std[1]), float(before_std[1]), places=6)
            np.testing.assert_allclose(after_action, before_action)
        finally:
            env.close()
