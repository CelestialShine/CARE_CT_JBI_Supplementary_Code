#!/usr/bin/env python3
"""Clinical-task profiles from validation-selection rows (portable adaptation).

The source is a hash-anchored completed scoring report, not production model
evidence or an authenticator for reusing raw predictions. Only the validation
model_selection partition contributes counts. This module uses the standard
library only: no provider engines, credentials, model calls, or remote access.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Mapping

SCHEMA = "arm-v2-validation-selection-profiles-v1"
SOURCE_SCHEMA = "official_CT_Bench/qa_clip.json"
SOURCE_REPORT_SCHEMA = "ctbench-native-suite-score-v1"
IMAGE_POLICY = "ordered_separate_original_images_no_concatenation"
NATIVE = "native_original"
TOP1 = "predicted_top1_per_original_image"
TOP1_MODEL = "gemini_maskrcnn_top1_per_original"
BASE_MODELS = frozenset({"azure", "gemini", "biomedclip_pretrained", "biomedclip_tunedbox", "biomedclip_tunednobox"})
BIO_MODELS = frozenset(model for model in BASE_MODELS if model.startswith("biomedclip_"))
MODELS = BASE_MODELS | {TOP1_MODEL}
TASKS = ("img2txt", "ct2txt", "img2attrib", "ct2attrib", "img2size")
STRATA = frozenset((task, visual) for task in TASKS for visual in ("bbox", "nobox"))
SHA = re.compile(r"[0-9a-f]{64}\Z")
Z95 = 1.959963984540054
STATUSES = frozenset({"success", "model_error", "invalid_output", "error"})
PROVENANCE_KEYS = frozenset({"report_sha256", "source_schema", "image_policy", "selection_split", "selection_partition",
                           "selection_cases", "selection_nobox_cases", "all_errors_itt", "source_kind"})
PROFILE_KEYS = frozenset({"model_id", "family", "input_condition", "n", "correct", "accuracy",
                        "invalid_or_error_count", "wilson95"})
PAIR_KEYS = frozenset({"base_model_id", "other_model_id", "same_family", "n", "base_wrong_count", "base_correct_count",
                     "other_correct_on_base_wrong_count", "other_wrong_on_base_correct_count", "joint_wrong_count",
                     "both_correct_count", "both_valid_count", "disagreement_count", "recovery_rate_when_base_wrong",
                     "harm_rate_when_base_correct", "valid_pair_disagreement_rate"})
CAVEATS = [
    "Only validation/model_selection aggregates are included; no test or held-out validation evaluation performance is used.",
    "These cases are selection data, not an independent evaluation of a proposed ARM version.",
    "Wilson 95% intervals are descriptive case-level binomial intervals. Related questions/slices from the same patient may be correlated; these are not patient-clustered confidence intervals.",
    "Both Gemini conditions belong to the same model family. Condition changes and agreement do not make their predictions independent votes.",
    "Every invalid output or model error is retained as an incorrect case. Conditional complementarity rates may have small denominators and are not guarantees for a new case.",
    "Disagreement counts compare answer choices only when both outputs are valid; both_valid_count is their explicit denominator.",
    "BioMedCLIP size outputs are uncalibrated diagnostics and are excluded from eligible profiles and pairs. Old ARM and first-choice replay outputs are excluded entirely.",
    "This artifact is review-only aggregate context, not a mandatory ranking/routing policy, calibration model, production raw-prediction authenticator, or authorization to run inference.",
]


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _require_sha(value: Any) -> None:
    if not isinstance(value, str) or not SHA.fullmatch(value):
        raise ValueError("A lowercase SHA-256 report commitment is required.")


def family(model: str) -> str:
    if model not in MODELS:
        raise ValueError("Unknown eligible model.")
    return "biomedclip" if model in BIO_MODELS else "gemini" if model in {"gemini", TOP1_MODEL} else "azure"


def condition(model: str) -> str:
    return TOP1 if model == TOP1_MODEL else NATIVE


def wilson95(correct: int, n: int) -> dict[str, float]:
    """Two-sided 95% score interval, with no patient-independence claim."""
    if type(correct) is not int or type(n) is not int or n <= 0 or not 0 <= correct <= n:
        raise ValueError("Wilson interval requires integer 0 <= correct <= n and n > 0.")
    p, z2 = correct / n, Z95 * Z95
    denominator = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denominator
    radius = Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denominator
    return {"low": max(0.0, center - radius), "high": min(1.0, center + radius)}


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _validate_selection_row(row: Mapping[str, Any]) -> None:
    required = {"model_id", "qa_id", "case_sha256", "split", "validation_partition", "q_type", "visual_condition",
                "bbox_type", "input_condition", "status", "prediction", "correct", "uncalibrated_diagnostic"}
    if not required.issubset(row):
        raise ValueError("Selection row lacks required case/result identities.")
    model = row["model_id"]
    if model not in MODELS or row["split"] != "validation" or row["validation_partition"] != "model_selection":
        raise ValueError("Only eligible validation-selection rows may reach the profile builder.")
    if (not isinstance(row["qa_id"], str) or not row["qa_id"].strip()
            or not isinstance(row["case_sha256"], str) or not SHA.fullmatch(row["case_sha256"])
            or (row["q_type"], row["visual_condition"]) not in STRATA
            or type(row["bbox_type"]) is not bool
            or row["visual_condition"] != ("bbox" if row["q_type"] == "txt2bbox" or row["bbox_type"] else "nobox")
            or row["input_condition"] != condition(model)):
        raise ValueError("Selection row case/task/visual/input-condition identity mismatch.")
    if model == TOP1_MODEL and (row["visual_condition"] != "nobox" or row["bbox_type"] is not False):
        raise ValueError("Per-original top1 is eligible only in original no-box strata.")
    if (type(row["correct"]) is not bool or row["status"] not in STATUSES
            or (row["status"] == "success" and row["prediction"] not in tuple("ABCD"))
            or (row["status"] != "success" and (row["prediction"] is not None or row["correct"] is not False))):
        raise ValueError("Invalid selection result; errors must be null predictions and incorrect ITT cases.")
    diagnostic = model in BIO_MODELS and row["q_type"] == "img2size"
    if row["uncalibrated_diagnostic"] is not diagnostic:
        raise ValueError("BioMedCLIP size diagnostic annotation mismatch.")


def _selected_rows(report: Mapping[str, Any], *, expected_selection_cases: int,
                   expected_nobox_cases: int) -> dict[str, dict[str, Mapping[str, Any]]]:
    if (report.get("schema_version") != SOURCE_REPORT_SCHEMA or report.get("source_schema") != SOURCE_SCHEMA
            or report.get("image_policy") != IMAGE_POLICY or report.get("all_failures_retained") is not True
            or not isinstance(report.get("rows"), list)):
        raise ValueError("Expected a completed native qa_clip score report with ITT failures retained.")
    if (type(expected_selection_cases) is not int or type(expected_nobox_cases) is not int
            or not 0 < expected_nobox_cases < expected_selection_cases):
        raise ValueError("Invalid expected selection/no-box cohort sizes.")
    indexed: dict[str, dict[str, Mapping[str, Any]]] = {model: {} for model in MODELS}
    normalized_ids: dict[str, set[str]] = {model: set() for model in MODELS}
    for row in report["rows"]:
        if not isinstance(row, Mapping):
            raise ValueError("Scored rows must be objects.")
        # Deliberately do not inspect any excluded result, answer, or metric.
        if (row.get("split") != "validation" or row.get("validation_partition") != "model_selection"
                or row.get("model_id") not in MODELS or row.get("q_type") in {"txt2img", "txt2bbox"}):
            continue
        _validate_selection_row(row)
        model, qa_id = row["model_id"], row["qa_id"]
        if qa_id.casefold() in normalized_ids[model]:
            raise ValueError("Duplicate model/case in selection cohort.")
        normalized_ids[model].add(qa_id.casefold())
        indexed[model][qa_id] = row
    reference = indexed["gemini"]
    if len(reference) != expected_selection_cases or {(r["q_type"], r["visual_condition"]) for r in reference.values()} != STRATA:
        raise ValueError("Selection must contain all five clinical tasks and ten task/condition strata.")
    if len({row["case_sha256"] for row in reference.values()}) != len(reference):
        raise ValueError("Different selection case ids share a case commitment.")
    metadata = ("qa_id", "case_sha256", "split", "validation_partition", "q_type", "visual_condition", "bbox_type")
    for model in BASE_MODELS:
        if set(indexed[model]) != set(reference):
            raise ValueError("Every native base model must cover exactly the same selection cases.")
        for qa_id, row in indexed[model].items():
            if any(row[field] != reference[qa_id][field] for field in metadata):
                raise ValueError("Native model source case/hash/stratum mismatch.")
    nobox = {qa_id for qa_id, row in reference.items() if row["visual_condition"] == "nobox"}
    if len(nobox) != expected_nobox_cases or set(indexed[TOP1_MODEL]) != nobox:
        raise ValueError("Top1 must cover exactly the complete native no-box selection subset.")
    if len({row["case_sha256"] for row in indexed[TOP1_MODEL].values()}) != len(nobox):
        raise ValueError("Different top1 selection cases share a derived case commitment.")
    for qa_id, row in indexed[TOP1_MODEL].items():
        if any(row[field] != reference[qa_id][field] for field in metadata if field != "case_sha256"):
            raise ValueError("Top1/native matched case stratum mismatch.")
        if row["case_sha256"] == reference[qa_id]["case_sha256"]:
            raise ValueError("Derived top1 case cannot reuse the native-original case commitment.")
    for qa_id in reference:
        matched = [rows[qa_id] for rows in indexed.values() if qa_id in rows]
        correct_choices = {row["prediction"] for row in matched if row["correct"]}
        if len(correct_choices) > 1 or any(row["status"] == "success" and not row["correct"]
                                           and row["prediction"] in correct_choices for row in matched):
            raise ValueError("Matched selection score rows disagree about answer correctness.")
    return indexed


def _profile(model: str, rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    n, correct = len(rows), sum(row["correct"] for row in rows)
    return {"model_id": model, "family": family(model), "input_condition": condition(model),
            "n": n, "correct": correct, "accuracy": correct / n,
            "invalid_or_error_count": sum(row["status"] != "success" for row in rows),
            "wilson95": wilson95(correct, n)}


def _pair(base: str, other: str, qa_ids: list[str], indexed: Mapping[str, Any]) -> dict[str, Any]:
    pairs = [(indexed[base][qa_id], indexed[other][qa_id]) for qa_id in qa_ids]
    base_correct = sum(first["correct"] for first, _ in pairs)
    base_wrong = len(pairs) - base_correct
    recover = sum(not first["correct"] and second["correct"] for first, second in pairs)
    harm = sum(first["correct"] and not second["correct"] for first, second in pairs)
    joint_wrong = sum(not first["correct"] and not second["correct"] for first, second in pairs)
    both_correct = sum(first["correct"] and second["correct"] for first, second in pairs)
    valid = [(first, second) for first, second in pairs if first["status"] == second["status"] == "success"]
    disagree = sum(first["prediction"] != second["prediction"] for first, second in valid)
    return {"base_model_id": base, "other_model_id": other, "same_family": family(base) == family(other),
            "n": len(pairs), "base_wrong_count": base_wrong, "base_correct_count": base_correct,
            "other_correct_on_base_wrong_count": recover, "other_wrong_on_base_correct_count": harm,
            "joint_wrong_count": joint_wrong, "both_correct_count": both_correct,
            "both_valid_count": len(valid), "disagreement_count": disagree,
            "recovery_rate_when_base_wrong": _rate(recover, base_wrong),
            "harm_rate_when_base_correct": _rate(harm, base_correct),
            "valid_pair_disagreement_rate": _rate(disagree, len(valid))}


def build_profiles(report: Mapping[str, Any], *, report_sha256: str,
                   expected_selection_cases: int,
                   expected_nobox_cases: int) -> dict[str, Any]:
    """Aggregate an already hash-checked report; never copy source row objects.

    Expected cohort counts are explicitly supplied by the recipient. The hash
    records provenance rather than contributing to a statistic: changing
    excluded rows changes only that provenance field.
    """
    _require_sha(report_sha256)
    indexed = _selected_rows(report, expected_selection_cases=expected_selection_cases,
                             expected_nobox_cases=expected_nobox_cases)
    grouped = defaultdict(list)
    for qa_id, row in indexed["gemini"].items():
        grouped[(row["q_type"], row["visual_condition"])].append(qa_id)
    strata = []
    for task, visual in sorted(grouped):
        qa_ids = sorted(grouped[(task, visual)])
        eligible = sorted((BASE_MODELS - BIO_MODELS if task == "img2size" else BASE_MODELS)
                          | ({TOP1_MODEL} if visual == "nobox" else set()))
        strata.append({"q_type": task, "visual_condition": visual, "n": len(qa_ids),
                       "profiles": [_profile(model, [indexed[model][qa_id] for qa_id in qa_ids]) for model in eligible],
                       "pairs": [_pair(base, other, qa_ids, indexed) for base in eligible for other in eligible if base != other]})
    result = {"schema_version": SCHEMA, "review_only": True,
              "provenance": {"report_sha256": report_sha256, "source_schema": SOURCE_SCHEMA, "image_policy": IMAGE_POLICY,
                             "selection_split": "validation", "selection_partition": "model_selection",
                             "selection_cases": expected_selection_cases, "selection_nobox_cases": expected_nobox_cases,
                             "all_errors_itt": True, "source_kind": "hash_anchored_completed_scoring_report_not_raw_prediction_authentication"},
              "strata": strata, "caveats": list(CAVEATS)}
    validate_profiles(result)
    return result


def _count(value: Any, n: int) -> None:
    if type(value) is not int or not 0 <= value <= n:
        raise ValueError("Aggregate counts must be nonnegative integers no larger than n.")


def validate_profiles(value: Mapping[str, Any]) -> None:
    """Strict aggregate-only schema; rejects injected per-case ids/data anywhere."""
    if not isinstance(value, Mapping) or set(value) != {"schema_version", "review_only", "provenance", "strata", "caveats"}:
        raise ValueError("Review profiles must contain only the approved aggregate fields.")
    if value["schema_version"] != SCHEMA or value["review_only"] is not True or value["caveats"] != CAVEATS:
        raise ValueError("Profile review-only boundary/caveats changed.")
    provenance = value["provenance"]
    if not isinstance(provenance, Mapping) or set(provenance) != PROVENANCE_KEYS:
        raise ValueError("Profile provenance contains missing or unapproved fields.")
    _require_sha(provenance["report_sha256"])
    if (provenance["source_schema"] != SOURCE_SCHEMA or provenance["image_policy"] != IMAGE_POLICY
            or provenance["selection_split"] != "validation" or provenance["selection_partition"] != "model_selection"
            or provenance["all_errors_itt"] is not True
            or provenance["source_kind"] != "hash_anchored_completed_scoring_report_not_raw_prediction_authentication"):
        raise ValueError("Profiles must use validation/model_selection native data only.")
    for key in ("selection_cases", "selection_nobox_cases"):
        if type(provenance[key]) is not int or provenance[key] <= 0:
            raise ValueError("Invalid selection cohort size.")
    if not isinstance(value["strata"], list) or len(value["strata"]) != len(STRATA):
        raise ValueError("Profiles require the ten clinical task/visual strata.")
    seen, total, total_nobox = set(), 0, 0
    for stratum in value["strata"]:
        if not isinstance(stratum, Mapping) or set(stratum) != {"q_type", "visual_condition", "n", "profiles", "pairs"}:
            raise ValueError("Stratum contains unapproved fields, possibly per-case data.")
        key = (stratum["q_type"], stratum["visual_condition"])
        n = stratum["n"]
        if key not in STRATA or key in seen or type(n) is not int or n <= 0:
            raise ValueError("Duplicate/invalid task stratum or denominator.")
        seen.add(key)
        total += n
        total_nobox += n if key[1] == "nobox" else 0
        expected = (BASE_MODELS - BIO_MODELS if key[0] == "img2size" else BASE_MODELS) | ({TOP1_MODEL} if key[1] == "nobox" else set())
        profiles = stratum["profiles"]
        if not isinstance(profiles, list) or len(profiles) != len(expected):
            raise ValueError("Eligible profile coverage mismatch.")
        indexed = {}
        for profile in profiles:
            if not isinstance(profile, Mapping) or set(profile) != PROFILE_KEYS:
                raise ValueError("Profile contains missing or unapproved fields, possibly per-case data.")
            model = profile["model_id"]
            if (model not in expected or model in indexed or profile["family"] != family(model)
                    or profile["input_condition"] != condition(model) or profile["n"] != n):
                raise ValueError("Profile model/family/condition/denominator mismatch.")
            _count(profile["correct"], n)
            _count(profile["invalid_or_error_count"], n)
            if profile["correct"] + profile["invalid_or_error_count"] > n:
                raise ValueError("Errors cannot be correct cases.")
            if profile["accuracy"] != profile["correct"] / n or profile["wilson95"] != wilson95(profile["correct"], n):
                raise ValueError("Profile accuracy or Wilson interval inconsistent with counts.")
            indexed[model] = profile
        expected_pairs = {(a, b) for a in expected for b in expected if a != b}
        pairs = stratum["pairs"]
        if not isinstance(pairs, list) or len(pairs) != len(expected_pairs):
            raise ValueError("Pairwise aggregate coverage mismatch.")
        pairs_seen = set()
        for pair in pairs:
            if not isinstance(pair, Mapping) or set(pair) != PAIR_KEYS:
                raise ValueError("Pair contains missing or unapproved fields, possibly per-case data.")
            pair_key = pair["base_model_id"], pair["other_model_id"]
            if (pair_key not in expected_pairs or pair_key in pairs_seen or pair["n"] != n
                    or pair["same_family"] is not (family(pair_key[0]) == family(pair_key[1]))):
                raise ValueError("Pair model/family/denominator mismatch.")
            pairs_seen.add(pair_key)
            for name in PAIR_KEYS:
                if name.endswith("_count"):
                    _count(pair[name], n)
            base_correct, base_wrong = pair["base_correct_count"], pair["base_wrong_count"]
            recover, harm = pair["other_correct_on_base_wrong_count"], pair["other_wrong_on_base_correct_count"]
            valid, disagree = pair["both_valid_count"], pair["disagreement_count"]
            base_errors = indexed[pair_key[0]]["invalid_or_error_count"]
            other_errors = indexed[pair_key[1]]["invalid_or_error_count"]
            if (base_correct != indexed[pair_key[0]]["correct"] or base_correct + base_wrong != n
                    or pair["both_correct_count"] + harm != base_correct
                    or pair["joint_wrong_count"] + recover != base_wrong
                    or pair["both_correct_count"] + recover != indexed[pair_key[1]]["correct"]
                    or not max(0, n - base_errors - other_errors) <= valid <= min(n - base_errors, n - other_errors)
                    or pair["both_correct_count"] > valid
                    or disagree > valid
                    or pair["recovery_rate_when_base_wrong"] != _rate(recover, base_wrong)
                    or pair["harm_rate_when_base_correct"] != _rate(harm, base_correct)
                    or pair["valid_pair_disagreement_rate"] != _rate(disagree, valid)):
                raise ValueError("Pair complementarity/disagreement counts or denominators are inconsistent.")
    if seen != STRATA or total != provenance["selection_cases"] or total_nobox != provenance["selection_nobox_cases"]:
        raise ValueError("Profile stratum totals do not match selection-only cohort provenance.")


def from_report_file(report_path: Path, report_sha256: str, *,
                     expected_selection_cases: int, expected_nobox_cases: int) -> dict[str, Any]:
    _require_sha(report_sha256)
    data = report_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != report_sha256:
        raise ValueError("Completed report does not match the supplied SHA-256 anchor.")
    return build_profiles(json.loads(data), report_sha256=report_sha256,
                          expected_selection_cases=expected_selection_cases,
                          expected_nobox_cases=expected_nobox_cases)


def write_new(path: Path, profiles: Mapping[str, Any]) -> None:
    validate_profiles(profiles)
    data = canonical_bytes(profiles)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o444)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--report-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-cases", type=int, required=True)
    parser.add_argument("--expected-nobox", type=int, required=True)
    args = parser.parse_args(argv)
    profiles = from_report_file(args.report, args.report_sha256,
                                expected_selection_cases=args.expected_cases,
                                expected_nobox_cases=args.expected_nobox)
    write_new(args.output, profiles)
    print(json.dumps({"review_only": True, "provider_calls": 0, "output": str(args.output),
                      "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                      "selection_cases": args.expected_cases, "selection_nobox_cases": args.expected_nobox}, sort_keys=True))


if __name__ == "__main__":
    main()
