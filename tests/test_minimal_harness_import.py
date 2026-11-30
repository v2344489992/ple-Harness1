import os
import subprocess
import sys
import unittest
from pathlib import Path


class MinimalHarnessImportTest(unittest.TestCase):
  def test_imports_without_model_credentials(self):
    harness_dir = Path(__file__).resolve().parents[1] / "minimal-harness"
    env = os.environ.copy()
    for key in ("MODEL_API_KEY", "OPENAI_API_KEY", "OPENAI_ADMIN_KEY"):
      env.pop(key, None)

    result = subprocess.run(
        [sys.executable, "-c", "import taskbridge; import serve; print('Imports OK')"],
        cwd=harness_dir,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    self.assertIn("Imports OK", result.stdout)


if __name__ == "__main__":
  unittest.main()
