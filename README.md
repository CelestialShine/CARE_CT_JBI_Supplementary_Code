# CARE-CT Code and Prompts

Coordinator, CTS reliability profiles, and ARM audit and finalization, with GPT or Gemini.

Requires Python 3.10 or newer. No additional packages are required.

## Quick start

Run from the extracted package directory:

```bash
python3 examples/prepare_inputs.py --output-dir "$PWD/example_inputs"
python3 examples/run_offline_demo.py --inputs "$PWD/example_inputs" \
  --run-dir "$PWD/demo_gpt" --backend gpt --score
python3 examples/run_offline_demo.py --inputs "$PWD/example_inputs" \
  --run-dir "$PWD/demo_gemini" --backend gemini --score
```

These demos use synthetic inputs and scripted responses, with no API calls. Demo scores are not model performance.

## Files

| Path | Content |
|---|---|
| `run.py` | Pipeline commands |
| `cts_arm/` | Coordinator, CTS, review stages, and scoring |
| `arm_api/` | GPT and Gemini clients |
| `prompts/`, `schemas/` | Instructions and output formats |
| `examples/` | Example inputs and offline demos |
| [USAGE.md](USAGE.md) | API execution, inputs, and stage commands |
