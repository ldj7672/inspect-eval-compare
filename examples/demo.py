"""Evaluate the same extraction questions under two different system prompts."""

import argparse
from pathlib import Path

from inspect_ai import Task
from inspect_ai import eval as run_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import GenerateConfig, Model, ModelOutput, get_model
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    Scorer,
    Target,
    accuracy,
    scorer,
)
from inspect_ai.solver import TaskState, generate, system_message

BASELINE = (
    "Extract the requested field. Answer with the value only. For amounts, omit "
    "the dollar sign. For dates, copy the format shown in the document."
)
CANDIDATE = (
    "Extract the requested field. Answer with the value only. For amounts, keep "
    "the dollar sign. For dates, use YYYY-MM-DD."
)
CASES = (
    ("regression", "Receipt total: $18.00\nWhat is the receipt total?", "18.00"),
    (
        "improvement",
        "Invoice date: April 7, 2026\nWhat is the invoice date?",
        "2026-04-07",
    ),
    ("stable", "Invoice number: R-17\nWhat is the invoice number?", "R-17"),
)
MOCK_RESPONSES = {
    BASELINE: ("18.00", "April 7, 2026", "R-17"),
    CANDIDATE: ("$18.00", "2026-04-07", "R-17"),
}


@scorer(metrics=[accuracy()])
def field_value() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        answer = state.output.completion.strip()
        return Score(
            value=CORRECT if answer == target.text else INCORRECT, answer=answer
        )

    return score


def mock_model() -> Model:
    question_index = {question: index for index, (_, question, _) in enumerate(CASES)}

    def respond(messages, tools, tool_choice, config):
        instructions = next(
            message.text for message in messages if message.role == "system"
        )
        question = next(message.text for message in messages if message.role == "user")
        answer = MOCK_RESPONSES[instructions][question_index[question]]
        return ModelOutput.from_content("mockllm/model", answer)

    return get_model("mockllm/model", custom_outputs=respond)


def generate_log(directory: Path, instructions: str, model: Model) -> Path:
    directory.mkdir(parents=True)
    [log] = run_eval(
        Task(
            name="paired-score-demo",
            dataset=[
                Sample(id=id_, input=question, target=target)
                for id_, question, target in CASES
            ],
            solver=[system_message(instructions), generate()],
            scorer=field_value(),
        ),
        model=model,
        log_dir=str(directory),
        log_format="eval",
        display="none",
    )
    if log.status != "success":
        reason = log.error.message if log.error is not None else log.status
        raise RuntimeError(f"Demo evaluation failed: {reason}")
    [path] = directory.glob("*.eval")
    return path


def generate_demo(directory: Path, model: Model | None = None) -> tuple[Path, Path]:
    model = mock_model() if model is None else model
    baseline = generate_log(directory / "baseline", BASELINE, model)
    candidate = generate_log(directory / "candidate", CANDIDATE, model)
    return baseline, candidate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory for the two runs")
    parser.add_argument("--model-dir", type=Path, help="Local Hugging Face model files")
    parser.add_argument("--device", default="cpu", help="Device for the local model")
    args = parser.parse_args()
    model = None
    if args.model_dir is not None:
        model_path = args.model_dir.resolve(strict=True)
        model = get_model(
            f"hf/{model_path.name}",
            model_path=str(model_path),
            tokenizer_path=str(model_path),
            local_files_only=True,
            device=args.device,
            batch_size=1,
            do_sample=False,
            config=GenerateConfig(max_tokens=20, max_connections=1, seed=0),
        )
    for path in generate_demo(args.directory, model):
        print(path)
