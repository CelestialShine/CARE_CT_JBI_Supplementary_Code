# Usage

Run commands from the extracted package directory. Use a new run directory for each experiment.

## Prepare examples

```bash
python3 examples/prepare_inputs.py --output-dir "$PWD/example_inputs"
```

This creates synthetic cases, ordered image files, an expert catalog/cache, CTS profiles, and separate scoring labels. Replace them with your study inputs for inference.

## Run the pipeline

Set `ARM_MODEL` to your available model or deployment ID. Set the credential environment variable for the selected backend:

| Backend | Credential variable |
|---|---|
| `gpt` | `OPENAI_API_KEY` |
| `gemini` | `GEMINI_API_KEY` |

```bash
export ARM_MODEL="YOUR_MODEL_ID"
python3 run.py run-all --backend gpt --model "$ARM_MODEL" \
  --cases /path/to/raw_cases.json --profiles /path/to/profiles.json \
  --catalog /path/to/expert_catalog.json --cache /path/to/expert_cache.json \
  --run-dir /path/to/new_run --live
```

Use `--backend gemini` for Gemini. Omit `--live` to prepare the first coordinator request for each case without sending it. A live run requires a different directory from a dry run.

Use `--cts off` to withhold CTS values; the complete profile file is still required. Use separate run directories for CTS ON and OFF. Optional `--parameters FILE`, `--base-url URL`, and `--api-key-env NAME` accept your configuration. No inference presets are supplied.

## Inputs

Supply four separate JSON files. Examples are in `examples/templates/`.

| File | Required content |
|---|---|
| Cases | `{"cases": [...]}`; each case has `blind_id`, `q_type`, `visual_condition`, `question`, A-D `options`, ordered `images`, `proposal: null`, `observed_history: []`, and `consulted_expert_ids: []` |
| Profiles | Frozen validation reliability and complementarity summaries by task and condition |
| Catalog | Exact expert identities and identity hashes |
| Cache | Fixed case-matched expert results, rationales, image references, and detector statuses |

Tasks are `img2txt`, `ct2txt`, `img2attrib`, `ct2attrib`, and `img2size`; conditions are `bbox` and `nobox`. Each image specifies `role`, `label`, absolute `path`, and file-byte `sha256`. Preserve image order and case/identity hashes.

The catalog contains `azure`, `gemini`, `biomedclip_pretrained`, `biomedclip_tunedbox`, `biomedclip_tunednobox`, and `gemini_maskrcnn_top1_per_original`. These are cache roles, separate from the selected coordinator/ARM backend. Expert predictions and detector views must already exist in the cache.

Keep labels, correctness flags, score reports, and previous review answers out of inference inputs. API requests are separate for each case and stage. Finalization receives structured audit findings, without the audit conversation.

## Score completed answers

```bash
python3 run.py score --run-dir /path/to/completed_run/arm \
  --labels /path/to/scoring_only/labels.json --output /path/to/new_scores.json
```

Labels use `{"cases": [{"blind_id": "...", "reference_option": "A"}, ...]}` and must match all assigned IDs. Keep labels and score outputs outside the inference directory.

All audits are sealed before requested cache additions are disclosed. Every valid proposal is finalized, including audit-retain cases. Final answers are sealed before scoring; failures and missing answers remain incorrect in the full denominator.

## Build CTS profiles

For the synthetic example report:

```bash
REPORT_SHA=$(python3 -c 'import json; print(json.load(open("example_inputs/input_hashes.json"))["validation_report_sha256"])')
python3 run.py build-cts --report example_inputs/validation_report.json \
  --report-sha256 "$REPORT_SHA" --expected-cases 20 --expected-nobox 10 \
  --output example_inputs/rebuilt_profiles.json
```

For study data, supply the intended report hash and actual counts. Only validation/model-selection rows contribute. CTS is aggregate reliability information, not a case-level probability.

## Run ARM from existing proposals

```bash
CACHE_SHA=$(python3 -c 'import hashlib; print(hashlib.sha256(open("/path/to/expert_cache.json","rb").read()).hexdigest())')
python3 run.py prepare-audits --backend gpt --model "$ARM_MODEL" \
  --cases /path/to/proposals.json --profiles /path/to/profiles.json \
  --catalog /path/to/expert_catalog.json --cache-sha256 "$CACHE_SHA" \
  --run-dir /path/to/new_arm_run
python3 run.py infer --run-dir /path/to/new_arm_run --stage audit --live
python3 run.py seal-audits --run-dir /path/to/new_arm_run
python3 run.py prepare-finals --run-dir /path/to/new_arm_run --cache /path/to/expert_cache.json
python3 run.py infer --run-dir /path/to/new_arm_run --stage finalize --live
python3 run.py seal-finals --run-dir /path/to/new_arm_run
```

Completed sealed stages may be reused only with unchanged inputs, code, images, and configuration. Partial coordinator runs require a new directory. Interrupted API attempts are not automatically resent; there are no hidden retries or fallback models. Run `python3 run.py COMMAND --help` for command options.
