import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestCppOracle(unittest.TestCase):
    def test_oracle(self):
        r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "cpp_oracle.py")],
                           capture_output=True, text=True)
        out = r.stdout + r.stderr
        self.assertIn(
            r.returncode, (0,), f"oracle failed:\n{out[-2000:]}")
        self.assertTrue(
            ("CPP ORACLE OK" in out) or ("g++ not found" in out)
            or ("skipped" in out), out)


if __name__ == "__main__":
    unittest.main()
