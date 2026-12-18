import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CheckCSVTests(unittest.TestCase):
    def run_check(self, text):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'series.csv'
            path.write_text(text, encoding='utf-8')
            script = Path(__file__).resolve().parents[1] / 'tools' / 'check_csv.py'
            return subprocess.run(
                [sys.executable, str(script), str(path)], capture_output=True, text=True
            )

    def test_timestamp_is_not_a_numeric_series(self):
        result = self.run_check('x,timestamp,y\n-1,2026-01-01,0\n2,2026-01-02,3e-8\n')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('2 rows', result.stdout)

    def test_invalid_value_identifies_row_and_column(self):
        for value in ('', ' ', 'NaN', 'inf', '-Infinity', '1e999', 'text'):
            with self.subTest(value=value):
                result = self.run_check(f'timestamp,x,y\na,0,1\nb,2,{value}\n')
                self.assertEqual(result.returncode, 1)
                self.assertIn('line 3, column y', result.stderr)
                self.assertEqual(result.stdout, '')

    def test_incomplete_inputs(self):
        for text in ('', 'x,y\n1,2\n', 'timestamp,x\n', 'timestamp,x\na\n',
                     'timestamp,x\n,2\n', 'timestamp,x\na,1,2\n'):
            with self.subTest(text=text):
                self.assertEqual(self.run_check(text).returncode, 1)
