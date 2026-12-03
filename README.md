# CARE-CT: coordinator, CTS and ARM

A portable implementation of the cache-based workflow:

**Frozen validation profiles → expert selection/comparison → provisional answer → ARM audit → optional cached consultation → independent finalization → post-seal scoring.**

GPT and Gemini use the same workflow, prompts and output contracts. You supply the available model/deployment ID. No real model version, inference-parameter preset, credential or patient data is bundled.

## Requirements

- Python 3.10 or newer.
- Python standard library only; no installation step or provider SDK is needed.
- For real inference, access to a model that accepts images and structured JSON output.

## Quick start: entirely offline

Run these commands from the extracted package directory:

```bash
python3 examples/prepare_inputs.py --output-dir "$PWD/example_inputs"

python3 examples/run_offline_demo.py \
  --inputs "$PWD/example_inputs" \
  --run-dir "$PWD/demo_gpt_offline" \
  --backend gpt --score

python3 examples/run_offline_demo.py \
  --inputs "$PWD/example_inputs" \
  --run-dir "$PWD/demo_gemini_offline" \
  --backend gemini --score
```

The offline demo uses **scripted mock responses**, not an AI service. It exercises both request/response adapters, coordinator routing, CTS use, global stage barriers, ARM finalization and scoring without credentials or network access. Its outputs and any scores are fictional plumbing checks, not experimental results or evidence of clinical performance.

Use new output directories for a fresh demonstration. The prepared example inputs can be shared by both demos.

## Check requests for a chosen backend

Set `ARM_MODEL` to your own model/deployment ID. A nonempty placeholder can be used for an offline request-format check; it is not a model recommendation.

```bash
export ARM_MODEL="YOUR_MODEL_ID"

python3 run.py run-all \
  --backend gpt --model "$ARM_MODEL" \
  --cases example_inputs/raw_cases.json \
  --profiles example_inputs/profiles.json \
  --catalog example_inputs/expert_catalog.json \
  --cache example_inputs/expert_cache.json \
  --run-dir demo_gpt_request_plan
```

For Gemini, use `--backend gemini`, your Gemini model ID, and a different run directory. Without `--live`, the CLI prepares only the first coordinator request for each case; it does not invent selections or produce ARM answers.

See [USAGE.md](USAGE.md) for real inference, individual stages, input formats, CTS construction, scoring and resume rules.

## Included example inputs

`examples/templates/` contains readable JSON inputs and tiny generated colored-square PNGs. `examples/prepare_inputs.py` copies them to your chosen directory, resolves image paths and verifies their hashes.

The examples contain three invented cases, a synthetic expert catalog/cache, and CTS profiles built from 20 invented validation-selection questions across the required task/condition strata. Their counts, predictions and reliability values are fabricated fixtures. The task labels match the software interface; the images are **not CT scans**. Reference options are kept separately under `scoring_only/`; they are never passed to the inference workflow, and the scorer reads them only after final sealing.

## Code map

| File | Purpose |
|---|---|
| `run.py` | CLI, backend/model choice and stage commands |
| `cts_arm/coordinator.py` | Primary selection, selective cached evidence and bounded comparisons |
| `cts_arm/validation_profiles.py` | CTS construction and profile validation |
| `cts_arm/cts.py` | Task/condition matching and CTS ON/OFF masking |
| `cts_arm/pipeline.py` | Input validation, budgets, cache disclosure and global seals |
| `cts_arm/workflow.py` | Full coordinator-to-final-answer orchestration |
| `cts_arm/scoring.py` | Descriptive scoring after complete final seals |
| `arm_api/backends.py` | GPT/Gemini request construction, transport and response parsing |
| `arm_api/execution.py` | Independent case/stage requests and failure records |
| `prompts/`, `schemas/` | Active instructions and structured-output contracts |

## Scope

This is a portable implementation for inspection and reuse, distinct from the historical hosted experiment runner. Each coordinator phase and ARM case/stage is a separate request; the current case's permitted history is supplied explicitly. No conversation state or previous-response ID is shared with another case. Experts and detector-derived views are supplied through authenticated fixed caches; the package does not generate those expert predictions or train a detector.

Generation fields are omitted unless supplied by the recipient; provider defaults can apply. Algorithmic rules, structured-output requirements and transport safeguards remain part of the implementation. Original experimental settings and prompt-recovery disclosures are separate from this portable package.
