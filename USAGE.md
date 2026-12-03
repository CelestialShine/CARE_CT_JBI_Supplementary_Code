# Usage and input guide

All commands below assume the extracted package directory is the working directory. Replace paths and model choices with your own. The examples contain no real medical data, model-version choices or inference presets.

## 1. Prepare the included synthetic inputs

```bash
python3 examples/prepare_inputs.py --output-dir "$PWD/example_inputs"
```

The preparation script can also be called by absolute path from another working directory. It resolves paths relative to its templates, copies the image assets, and writes absolute image paths into the generated JSON. If you move the prepared inputs, regenerate them rather than changing paths inconsistently.

| Generated file | Meaning |
|---|---|
| `raw_cases.json` | Three synthetic cases, with no proposal or prior expert history |
| `expert_catalog.json` | Synthetic identities for the six expert roles required by the interface |
| `expert_cache.json` | Fixed invented expert predictions, rationales and authorized derived-view records |
| `validation_report.json` | Fabricated validation-selection rows for profile construction |
| `profiles.json` | Schema-valid CTS profiles derived from those fabricated rows |
| `assets/` | Nonmedical colored-square PNG images |
| `scoring_only/labels.json` | Synthetic reference options; never a reviewer input |
| `input_hashes.json` | Input file hashes, including the cache and validation-report commitments |
| `FIXTURE_NOTICE.txt` | Explicit synthetic-data notice |

The profile builder requires all five supported task labels crossed with `bbox`/`nobox`, even when the current cases use only one task. The example report therefore contains two invented questions in each of ten strata: 20 total and ten NoBox. These are fixture counts, not clinical cohort sizes or inference settings.

## 2. Run the whole pipeline with scripted responses

```bash
python3 examples/run_offline_demo.py --inputs "$PWD/example_inputs" \
  --run-dir "$PWD/demo_gpt_offline" --backend gpt --score

python3 examples/run_offline_demo.py --inputs "$PWD/example_inputs" \
  --run-dir "$PWD/demo_gemini_offline" --backend gemini --score
```

This example runner always injects a scripted sender and blocks real network/credential access. It has no live-inference switch. Scripted selections and answers only demonstrate the software flow. The optional score is computed after the full final seal and written outside the inference directory; it must not be interpreted as AI or clinical performance.

## 3. Prepare real-provider requests without sending them

```bash
export ARM_MODEL="YOUR_MODEL_ID"

python3 run.py run-all --backend gpt --model "$ARM_MODEL" \
  --cases "$PWD/example_inputs/raw_cases.json" \
  --profiles "$PWD/example_inputs/profiles.json" \
  --catalog "$PWD/example_inputs/expert_catalog.json" \
  --cache "$PWD/example_inputs/expert_cache.json" \
  --run-dir "$PWD/demo_gpt_dryrun"
```

Change the backend to `gemini`, supply its model ID, and choose a new output directory for Gemini. No API key is read and no sender is called in a dry run. Only `select_primary` request plans are written under `RUN_DIR/coordinator/api_requests/<blind_id>/`; later requests depend on judgments that do not yet exist. There is no completed ARM output to score.

**A dry-run coordinator directory cannot be continued as a live run. Use a different directory for live inference.**

## 4. Run with your selected provider

For a real study, first replace the toy inputs with your authenticated cases, profiles, expert identities and fixed caches. Set your available model ID and the credential environment variable using your own account/environment. No credential value belongs in a source file or JSON input.

| Backend | Credential environment-variable name |
|---|---|
| `--backend gpt` | `OPENAI_API_KEY` |
| `--backend gemini` | `GEMINI_API_KEY` |

The following is a live-execution command template. It sends case text and image bytes to the provider and must use a fresh run directory:

```bash
python3 run.py run-all --backend gpt --model "$ARM_MODEL" \
  --cases /path/to/raw_cases.json \
  --profiles /path/to/profiles.json \
  --catalog /path/to/expert_catalog.json \
  --cache /path/to/expert_cache.json \
  --run-dir /path/to/new_live_run --live
```

For Gemini, change `--backend` and supply your own Gemini model ID. The coordinator and ARM use the chosen configuration in `run-all`. The separate stage commands permit separately prepared runs when needed.

No temperature, reasoning/thinking level, sampling seed, output-token limit or image-detail preset is bundled. Optional `--parameters /path/to/your_parameters.json` accepts caller-owned supported fields; omitted fields remain omitted, with provider defaults potentially applying. `--base-url` and `--api-key-env` allow a compatible endpoint and a different credential-variable name. Alternatively, use your own `--backend-config` file; do not combine it with the backend/model/parameter flags. Configuration is frozen before review.

## 5. Expected outputs and scoring

A completed `run-all` directory contains:

```text
RUN_DIR/
  coordinator/
    proposals.json
    coordinator_seal.json
    api_requests/ ... api_records/ ...
  arm/
    audit_jobs/ ... audit_outputs/ ...
    audit_seal.json
    finalize_jobs/ ... finalize_outputs/ ...
    final_seal.json
    sealed_policy_outputs.json
  workflow_completion.json
```

The full audit seal precedes the optional extra-cache disclosure. Finalization includes every valid proposal, including audit-retain and failed-audit cases. Missing final answers and upstream failures remain in the assigned denominator. No earlier answer fills a missing output.

Score only the completed ARM directory, using labels and a new output file outside it:

```bash
python3 run.py score --run-dir /path/to/completed_run/arm \
  --labels /path/to/scoring_only/labels.json \
  --output /path/to/new_scores.json
```

The scorer verifies complete stage materials, output membership and all seals before reading labels. Labels must contain exactly the same case IDs. It reports descriptive accuracy and corrections/harms versus the actual proposal; it does not reproduce the manuscript's full statistical analysis.

## 6. Build CTS profiles from a report

For the included invented validation report:

```bash
REPORT_SHA=$(python3 -c 'import json; print(json.load(open("example_inputs/input_hashes.json"))["validation_report_sha256"])')

python3 run.py build-cts \
  --report example_inputs/validation_report.json --report-sha256 "$REPORT_SHA" \
  --expected-cases 20 --expected-nobox 10 \
  --output example_inputs/rebuilt_profiles.json
```

For real inputs, supply the actual counts and the SHA of the intended report. Only `validation` / `model_selection` rows contribute. CTS consists of fixed task/condition-specific reliability and complementarity summaries, not a case-level probability. `--cts off` retains the identities/schema/order but withholds empirical values; it still validates and freezes the supplied complete profile file. Use a separate run directory for each CTS condition.

## 7. Use individual stages

Run only the upstream coordinator:

```bash
python3 run.py coordinate --backend gpt --model "$ARM_MODEL" \
  --cases /path/to/raw_cases.json --profiles /path/to/profiles.json \
  --catalog /path/to/expert_catalog.json --cache /path/to/expert_cache.json \
  --run-dir /path/to/new_coordinator_run --live
```

Or start ARM from authentic existing pre-audit proposals:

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

Without `--live`, `infer` prepares request records only and does not write completed judgments. Never manually invent model outputs to satisfy a seal.

## 8. Input contracts

### Raw cases and images

The top-level wrapper is exactly `{"cases": [...]}`. Each raw case contains `blind_id`, `q_type`, `visual_condition`, `question`, four `options` under A-D, ordered `images`, `proposal: null`, `observed_history: []` and `consulted_expert_ids: []`. Raw cases contain original images only. The supported task labels are `img2txt`, `ct2txt`, `img2attrib`, `ct2attrib` and `img2size`; conditions are `bbox` and `nobox`. Supply cases, profiles, catalog and cache as four distinct JSON files.

Each image specifies `role`, `label`, `path` and `sha256`. Use absolute image paths, as the preparation script does. Source input images are PNG/JPEG/WebP bytes, attached separately and in declared order. The cached-case commitment binds task, condition, question, options and ordered original labels/image-file hashes; it does not include the image path or blind ID. These hashes cover encoded file bytes, not decoded pixels.

### Expert catalog and cache

The catalog covers exactly these role IDs: `azure`, `gemini`, `biomedclip_pretrained`, `biomedclip_tunedbox`, `biomedclip_tunednobox` and `gemini_maskrcnn_top1_per_original`. They identify cached experts, not the selectable coordinator/ARM backend. In particular, the cached `azure` role does not configure the GPT API client.

Catalog identity hashes must match each cache entry. Cache entries supply `result` (`status`, `prediction`, `rationale`), `images`, `identity_sha256` and `detector_statuses`. Freeze the cache before selection. It reveals only requested eligible evidence; missing evidence does not trigger a fresh expert call. An eligible NoBox specialist's predicted views must map one-to-one to the originals and remain separate from them. They are not ground-truth boxes.

### Scoring labels

The separate label file is exactly `{"cases": [{"blind_id": "...", "reference_option": "A"}, ...]}` with one A-D reference per assigned case. Do not put labels, correctness flags, score reports or old audit/final answers into reviewer inputs. The known-key checks do not sanitize arbitrary free text; input curation remains the data owner's responsibility.

## 9. Context and restart behavior

Each coordinator phase and each ARM case/stage is a fresh API request, with only its explicitly supplied case history. Finalization receives the structured audit record rather than the audit conversation. This portable isolation differs from the historical hosted batching arrangement and does not recreate that service's internal prompts or immutable backend.

Coordinator reuse requires a fully completed seal with unchanged inputs, code, configuration and image hashes. Partial or dry-run coordinator runs require a new directory. ARM reuses terminal records; a durable attempt without a response record becomes an unknown-delivery failure and is not automatically resent. There are no hidden provider retries, model-based JSON repair or fallback models. Preserve the records when investigating interruption. A stale `.inference.lock` should only be removed after confirming no process owns it.

Request and response records can contain full case text and encoded images. Keep real-study run directories in appropriate protected storage; the included synthetic examples are intended for public inspection and offline software checks only.
