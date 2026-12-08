import json
import os
import subprocess
import sys
import tempfile
import unittest

import main


class TestMainCLI(unittest.TestCase):
    def test_list_models_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.assertEqual(main.list_models(tmpdir), [])

    def test_list_models_finds_nested_and_root(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root_model = os.path.join(tmpdir, "model.keras")
            sub_dir = os.path.join(tmpdir, "run_01")
            os.makedirs(sub_dir)
            nested_model = os.path.join(sub_dir, "model.keras")
            with open(root_model, "w") as f:
                f.write("")
            with open(nested_model, "w") as f:
                f.write("")

            found = main.list_models(tmpdir)
            self.assertEqual(found, sorted([root_model, nested_model]))

    def test_cli_help_exits_zero(self):
        result = subprocess.run(
            [sys.executable, "main.py", "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("Closed-system speech POC CLI.", result.stdout)

    def test_default_config_valid_json(self):
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "config", "default.json"
        )
        with open(config_path, "r") as f:
            data = json.load(f)
        self.assertIn("sample_rate", data)
        self.assertIn("train", data)
        self.assertIn("mic_filter", data)


if __name__ == "__main__":
    unittest.main()
