import contextlib
import io
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from infer import main


ROOT = Path(__file__).resolve().parents[1]
TOKEN_IDS = ["1"] * 32


class InferenceCliTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", "-S", "infer.py", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )

    def test_help_requires_no_ml_dependencies(self):
        result = self.run_cli("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--tokens", result.stdout)

    def test_wrong_token_count_fails_before_loading_model(self):
        result = self.run_cli("--tokens", "1", "2")
        self.assertEqual(result.returncode, 2)
        self.assertIn("requires exactly 32 token IDs (received 2)", result.stderr)

    def test_out_of_range_token_fails_before_loading_model(self):
        for bad_id in ("-1", "5000"):
            with self.subTest(token=bad_id):
                result = self.run_cli("--tokens", *TOKEN_IDS[:-1], bad_id)
                self.assertEqual(result.returncode, 2)
                self.assertIn("IDs must be between 0 and 4999", result.stderr)

    def test_explicit_tokens_reach_the_interpreter_as_one_batch(self):
        numpy = Mock()
        numpy.argmax.return_value = [7]
        numpy.max.return_value = [0.75]
        tensorflow = Mock()
        interpreter = tensorflow.lite.Interpreter.return_value
        details = {"index": 2, "shape": (1, 32), "dtype": "int32"}
        interpreter.get_input_details.return_value = [details]
        interpreter.get_output_details.return_value = [details]
        output = io.StringIO()

        with patch.dict(sys.modules, {"numpy": numpy, "tensorflow": tensorflow}):
            with contextlib.redirect_stdout(output):
                main(["--tokens", *TOKEN_IDS])
                main([])

        numpy.asarray.assert_called_once_with([[1] * 32], dtype=numpy.int32)
        numpy.random.randint.assert_called_once_with(0, 5000, size=(1, 32), dtype=numpy.int32)
        self.assertEqual(
            [entry.args for entry in interpreter.set_tensor.call_args_list],
            [(2, numpy.asarray.return_value), (2, numpy.random.randint.return_value)],
        )
        self.assertEqual(interpreter.invoke.call_count, 2)
        self.assertIn("Predicted class ID: 7", output.getvalue())
