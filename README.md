# Compare Inspect AI eval logs

Two agent runs can have the same accuracy while passing different cases. `inspect-eval-compare` reads two saved [Inspect AI](https://inspect.aisi.org.uk/) logs and reports the individual improvements and regressions. It can be used after changing a system prompt, tool, or model and rerunning a fixed set of user questions.

For example, a document assistant can gain the ability to format dates while breaking the expected format for receipt totals. If it still extracts invoice numbers, both runs get two of three cases right. The comparison shows which two outcomes changed.

## Try it locally

Install with Python 3.11 or later.

```sh
python -m pip install -e .
python examples/demo.py /tmp/inspect-compare-demo
```

The demo uses the same user questions, input documents, expected answers, and scorer for both runs. It changes the system instructions through an Inspect solver. The mock model makes the outcome reproducible. Each run answers two of three samples correctly, with one regression and one improvement.

```sh
inspect-eval-compare /tmp/inspect-compare-demo/baseline/*.eval \
  /tmp/inspect-compare-demo/candidate/*.eval --scorer field_value
```

Existing `.eval` and `.json` logs work too. Pass the name of a binary scorer in your logs.

### Run the prompt experiment with a local model

With Hugging Face model files already downloaded, install the optional inference dependencies and pass the directory to the same demo:

```sh
python -m pip install torch transformers accelerate
HF_HUB_OFFLINE=1 python examples/demo.py /tmp/inspect-compare-local \
  --model-dir /path/to/local-model --device cpu
inspect-eval-compare /tmp/inspect-compare-local/baseline/*.eval \
  /tmp/inspect-compare-local/candidate/*.eval --scorer field_value --json
```

The mock demo has fixed outcomes. The local model's results depend on how it responds to the instructions.

## Use it in CI

```sh
inspect-eval-compare baseline.eval candidate.eval \
  --scorer field_value --json --fail-on-regression
```

- `0` means the comparison completed. With the gate enabled, every sample is comparable and none regressed.
- `1` means the gate found at least one comparable sample that regressed.
- `2` means the inputs are invalid or, with the gate enabled, some sample pairs cannot be compared.

The report counts regressions, improvements, unchanged pairs, samples present in only one run, changed sample data, and unscored pairs. Aggregate correct counts use comparable pairs. JSON reports include each log's filename, eval ID, and model, along with the affected sample IDs, epochs, and outcomes. A comparison reads stored results and requires no model calls.

For stochastic evaluations, use the report to identify cases to rerun. The gate treats each observed correct-to-incorrect change as a failure and works best on stable test cases.

Use the same task and scorer implementation for both runs. The tool checks the recorded task name and version, and checks the selected scorer's options when both logs declare it. It pairs samples by ID and epoch and verifies their recorded input, target, choices, file references, and setup. Scoring supports Inspect's `C`/`I`, booleans, and numeric `1`/`0`. Missing scores, `NaN`, errored samples, and invalidated samples are unscored. The comparison reflects the data stored in the logs, including any omissions when they were written.

## Run the tests

```sh
python -m unittest discover -s tests -v
```
