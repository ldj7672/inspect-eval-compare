import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from inspect_ai.log import read_eval_log, write_eval_log

from examples.demo import BASELINE, CANDIDATE, generate_demo
from inspect_eval_compare.cli import main


class CompareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.baseline, cls.candidate = generate_demo(cls.root)

    def run_cli(self, *flags, baseline=None, candidate=None, scorer="field_value"):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(
                [
                    str(baseline or self.baseline),
                    str(candidate or self.candidate),
                    "--scorer",
                    scorer,
                    *flags,
                ]
            )
        return status, stdout.getvalue(), stderr.getvalue()

    def write_log(self, log, file_name):
        path = self.root / file_name
        write_eval_log(log, path)
        return path

    def test_equal_accuracy_hides_a_regression(self):
        status, stdout, stderr = self.run_cli("--json", "--fail-on-regression")
        self.assertEqual(status, 1)
        self.assertEqual(stderr, "")
        report = json.loads(stdout)
        self.assertEqual(report["comparable"], 3)
        self.assertEqual(report["baseline_correct"], 2)
        self.assertEqual(report["candidate_correct"], 2)
        self.assertEqual(report["baseline"]["log_file"], self.baseline.name)
        self.assertEqual(report["candidate"]["log_file"], self.candidate.name)
        self.assertNotEqual(
            report["baseline"]["eval_id"], report["candidate"]["eval_id"]
        )
        outcomes = {item["sample_id"]: item["outcome"] for item in report["changes"]}
        self.assertEqual(
            outcomes, {"regression": "regression", "improvement": "improvement"}
        )

    def test_demo_keeps_test_inputs_fixed_when_system_prompt_changes(self):
        baseline = read_eval_log(self.baseline)
        candidate = read_eval_log(self.candidate)
        by_id = {sample.id: sample for sample in candidate.samples}
        for sample in baseline.samples:
            other = by_id[sample.id]
            self.assertEqual((sample.input, sample.target), (other.input, other.target))
            self.assertEqual(sample.messages[0].role, "system")
            self.assertEqual(other.messages[0].role, "system")
            self.assertEqual(sample.messages[0].text, BASELINE)
            self.assertEqual(other.messages[0].text, CANDIDATE)

    def test_same_log_passes_ci_gate(self):
        status, stdout, stderr = self.run_cli(
            "--fail-on-regression", candidate=self.baseline
        )
        self.assertEqual(status, 0)
        self.assertIn("3 unchanged", stdout)
        self.assertEqual(stderr, "")

    def test_mixed_formats_and_unpaired_or_unscored_samples(self):
        candidate = read_eval_log(self.candidate)
        samples = {sample.id: sample for sample in candidate.samples}
        samples["stable"].id = "new"
        samples["regression"].target = "changed target"
        samples["improvement"].scores = None
        path = self.write_log(candidate, "different.json")

        status, stdout, stderr = self.run_cli(
            "--json", "--fail-on-regression", candidate=path
        )
        self.assertEqual(status, 2)
        self.assertIn("could not be compared", stderr)
        report = json.loads(stdout)
        self.assertEqual(report["comparable"], 0)
        for outcome in (
            "changed_sample",
            "baseline_only",
            "candidate_only",
            "unscored",
        ):
            self.assertEqual(report["counts"][outcome], 1)

    def test_epochs_are_compared_separately(self):
        baseline = read_eval_log(self.baseline)
        candidate = read_eval_log(self.candidate)
        for log, score in ((baseline, "C"), (candidate, "I")):
            first = next(sample for sample in log.samples if sample.id == "stable")
            repeated = first.model_copy(deep=True, update={"epoch": 2})
            repeated.scores["field_value"].value = score
            log.samples.append(repeated)
            log.results.total_samples += 1
        baseline_path = self.write_log(baseline, "epochs-baseline.json")
        candidate_path = self.write_log(candidate, "epochs-candidate.json")

        status, stdout, _ = self.run_cli(
            "--json", baseline=baseline_path, candidate=candidate_path
        )
        self.assertEqual(status, 0)
        report = json.loads(stdout)
        self.assertEqual(report["comparable"], 4)
        self.assertEqual(report["counts"]["regression"], 2)
        self.assertIn(
            {
                "sample_id": "stable",
                "epoch": 2,
                "outcome": "regression",
                "baseline_correct": True,
                "candidate_correct": False,
            },
            report["changes"],
        )

    def test_nonbinary_score_returns_an_error(self):
        candidate = read_eval_log(self.candidate)
        candidate.samples[0].scores["field_value"].value = 0.7
        path = self.write_log(candidate, "graded.json")

        status, stdout, stderr = self.run_cli("--json", candidate=path)
        self.assertEqual(status, 2)
        self.assertEqual(stdout, "")
        self.assertIn("non-binary score", stderr)

    def test_scorer_option_changes_are_rejected(self):
        candidate = read_eval_log(self.candidate)
        candidate.eval.scorers[0].options = {"location": "end"}
        path = self.write_log(candidate, "different-scorer.json")

        status, _, stderr = self.run_cli(candidate=path)
        self.assertEqual(status, 2)
        self.assertIn("different options", stderr)

    def test_missing_scorer_is_reported(self):
        status, _, stderr = self.run_cli(scorer="unknown")
        self.assertEqual(status, 2)
        self.assertIn("Scorer 'unknown' was not found", stderr)

    def test_malformed_file_returns_an_error(self):
        path = self.root / "invalid.eval"
        path.write_text("This is not a log.")

        status, stdout, stderr = self.run_cli(candidate=path)
        self.assertEqual(status, 2)
        self.assertEqual(stdout, "")
        self.assertIn("Cannot read log header", stderr)
