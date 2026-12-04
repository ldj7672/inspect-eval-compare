from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile

from inspect_ai.log import EvalLog, read_eval_log, read_eval_log_samples
from inspect_ai.scorer import CORRECT, INCORRECT

SampleKey = tuple[int | str, int]

OUTCOMES = (
    "regression",
    "improvement",
    "unchanged",
    "baseline_only",
    "candidate_only",
    "changed_sample",
    "unscored",
)
COMPARABLE_OUTCOMES = ("regression", "improvement", "unchanged")


class ComparisonError(Exception):
    """The files cannot be compared using the selected scorer."""


@dataclass(frozen=True)
class SampleResult:
    content_digest: str
    correct: bool | None


@dataclass(frozen=True)
class Change:
    sample_id: int | str
    epoch: int
    outcome: str
    baseline_correct: bool | None
    candidate_correct: bool | None


@dataclass(frozen=True)
class RunIdentity:
    log_file: str
    eval_id: str | None
    model: str


@dataclass
class Comparison:
    task: str
    scorer: str
    baseline: RunIdentity
    candidate: RunIdentity
    counts: dict[str, int]
    baseline_correct: int
    candidate_correct: int
    changes: list[Change]

    @property
    def comparable(self) -> int:
        return sum(self.counts[key] for key in COMPARABLE_OUTCOMES)

    @property
    def incomplete(self) -> bool:
        return self.comparable == 0 or self.comparable < sum(self.counts.values())


def read_header(path: Path) -> EvalLog:
    if path.suffix not in {".eval", ".json"} or not path.is_file():
        raise ComparisonError(f"Expected a local .eval or .json file at {path}")
    try:
        header = read_eval_log(path, header_only=True)
    except (OSError, ValueError, RuntimeError, BadZipFile) as error:
        raise ComparisonError(
            f"Cannot read log header for {path}: {type(error).__name__}"
        ) from error
    if header.status != "success":
        raise ComparisonError(
            f"{path} has status {header.status!r}. Use a completed log."
        )
    return header


def binary_score(value: object, path: Path, sample: SampleKey) -> bool | None:
    if isinstance(value, str):
        if value == CORRECT:
            return True
        if value == INCORRECT:
            return False
    if isinstance(value, (bool, int, float)):
        if value == 1:
            return True
        if value == 0:
            return False
    if isinstance(value, float) and math.isnan(value):
        return None
    raise ComparisonError(
        f"{path}: sample {sample[0]!r}, epoch {sample[1]} has a non-binary score. "
        "Choose a scorer that returns C/I, true/false, or 1/0."
    )


def read_results(
    path: Path, header: EvalLog, scorer: str
) -> dict[SampleKey, SampleResult]:
    results = {}
    scorer_found = any(spec.name == scorer for spec in header.eval.scorers or [])
    try:
        if path.suffix == ".json" or header.eval.dataset.sample_ids is None:
            samples = read_eval_log(path, resolve_attachments="core").samples or []
        else:
            samples = read_eval_log_samples(
                path,
                all_samples_required=False,
                resolve_attachments="core",
                exclude_fields={
                    "events",
                    "events_data",
                    "messages",
                    "store",
                    "timelines",
                },
            )
        for sample in samples:
            key = (sample.id, sample.epoch)
            if key in results:
                raise ComparisonError(f"{path}: duplicate sample and epoch {key!r}")
            fields = sample.model_dump(
                mode="json", include={"input", "target", "choices", "files", "setup"}
            )
            digest = sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
            score = (sample.scores or {}).get(scorer)
            scorer_found |= score is not None
            correct = None
            if (
                score is not None
                and sample.error is None
                and sample.invalidation is None
            ):
                correct = binary_score(score.value, path, key)
            results[key] = SampleResult(digest, correct)
    except (OSError, ValueError, RuntimeError, IndexError, BadZipFile) as error:
        raise ComparisonError(
            f"Cannot read samples in {path}: {type(error).__name__}"
        ) from error
    if not results:
        raise ComparisonError(f"{path} has no sample data")
    if not scorer_found:
        raise ComparisonError(f"Scorer {scorer!r} was not found in {path}")
    if header.results is not None and len(results) != header.results.total_samples:
        raise ComparisonError(
            f"{path} contains {len(results)} samples. The run planned "
            f"{header.results.total_samples}."
        )
    return results


def classify(baseline: SampleResult | None, candidate: SampleResult | None) -> str:
    if baseline is None:
        return "candidate_only"
    if candidate is None:
        return "baseline_only"
    if baseline.content_digest != candidate.content_digest:
        return "changed_sample"
    if baseline.correct is None or candidate.correct is None:
        return "unscored"
    if baseline.correct == candidate.correct:
        return "unchanged"
    return "regression" if baseline.correct else "improvement"


def compare(baseline_path: Path, candidate_path: Path, scorer: str) -> Comparison:
    baseline_header = read_header(baseline_path)
    candidate_header = read_header(candidate_path)
    baseline_eval = baseline_header.eval
    candidate_eval = candidate_header.eval
    if (baseline_eval.task, baseline_eval.task_version) != (
        candidate_eval.task,
        candidate_eval.task_version,
    ):
        raise ComparisonError("The two logs must use the same task name and version")

    baseline_specs = [s for s in baseline_eval.scorers or [] if s.name == scorer]
    candidate_specs = [s for s in candidate_eval.scorers or [] if s.name == scorer]
    if len(baseline_specs) > 1 or len(candidate_specs) > 1:
        raise ComparisonError(f"Scorer {scorer!r} has multiple declarations")
    if (
        baseline_specs
        and candidate_specs
        and ((baseline_specs[0].options or {}) != (candidate_specs[0].options or {}))
    ):
        raise ComparisonError(
            f"Scorer {scorer!r} uses different options in the two logs"
        )

    baseline = read_results(baseline_path, baseline_header, scorer)
    candidate = read_results(candidate_path, candidate_header, scorer)
    report = Comparison(
        task=baseline_eval.task,
        scorer=scorer,
        baseline=RunIdentity(
            baseline_path.name, baseline_eval.eval_id, baseline_eval.model
        ),
        candidate=RunIdentity(
            candidate_path.name, candidate_eval.eval_id, candidate_eval.model
        ),
        counts=dict.fromkeys(OUTCOMES, 0),
        baseline_correct=0,
        candidate_correct=0,
        changes=[],
    )
    keys = sorted(
        baseline.keys() | candidate.keys(),
        key=lambda k: (str(k[0]), type(k[0]).__name__, k[1]),
    )
    for key in keys:
        before = baseline.get(key)
        after = candidate.get(key)
        outcome = classify(before, after)
        report.counts[outcome] += 1
        if outcome in COMPARABLE_OUTCOMES:
            report.baseline_correct += int(
                before is not None and before.correct is True
            )
            report.candidate_correct += int(after is not None and after.correct is True)
        if outcome != "unchanged":
            report.changes.append(
                Change(
                    *key,
                    outcome,
                    before.correct if before is not None else None,
                    after.correct if after is not None else None,
                )
            )
    return report


def print_report(report: Comparison) -> None:
    print(f"{report.task} ({report.scorer})")
    print(f"Baseline  {report.baseline.log_file} ({report.baseline.model})")
    print(f"Candidate {report.candidate.log_file} ({report.candidate.model})")
    print(
        f"Correct on {report.comparable} comparable pairs "
        f"(baseline {report.baseline_correct}, candidate {report.candidate_correct})"
    )
    print(
        ", ".join(
            f"{count} {key.replace('_', ' ')}" for key, count in report.counts.items()
        )
    )
    for change in report.changes:
        print(
            f"  {change.outcome.replace('_', ' ')}  {change.sample_id!r} (epoch {change.epoch})"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare two completed Inspect AI eval logs."
    )
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--scorer", required=True, help="Name of the binary scorer to compare"
    )
    parser.add_argument(
        "--json", action="store_true", help="Write a machine-readable report"
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit 1 on regressions or 2 if some samples cannot be compared",
    )
    args = parser.parse_args(argv)

    try:
        report = compare(args.baseline, args.candidate, args.scorer)
    except ComparisonError as error:
        print(f"inspect-eval-compare: {error}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps({**asdict(report), "comparable": report.comparable}, indent=2))
    else:
        print_report(report)
    if args.fail_on_regression and report.incomplete:
        print(
            "inspect-eval-compare: some sample pairs could not be compared",
            file=sys.stderr,
        )
        return 2
    return int(args.fail_on_regression and report.counts["regression"] > 0)


if __name__ == "__main__":
    sys.exit(main())
