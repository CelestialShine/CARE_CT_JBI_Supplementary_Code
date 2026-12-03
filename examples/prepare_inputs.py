#!/usr/bin/env python3
"""Copy and validate the explicitly synthetic examples; performs no inference.

Use --output-dir to choose a new directory. Repeating the command may reuse
identical files, but different existing bytes are never overwritten. Image
paths in the human-readable templates are relative to templates/. Prepared
JSON uses absolute paths to copied images in the chosen output directory.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

# Find the adjacent package even when invoked from a different working directory.
sys.dont_write_bytecode = True
PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))

from cts_arm import coordinator as C
from cts_arm import pipeline as P
from cts_arm import validation_profiles as V


TEMPLATES = Path(__file__).resolve().parent / "templates"
FIXTURE_NOTICE = "SYNTHETIC FIXTURE ONLY: all examples and statistics are fabricated; no medical data or model inference."
EXPECTED_SELECTION_CASES = 20
EXPECTED_NOBOX_CASES = 10


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def validate_cache(document, cases, catalog):
    """Check every eligible cached item without revealing it to any model."""
    bank = C._cache(document, cases)
    P.require(set(bank) == {case["blind_id"] for case in cases}, "Fixture cache membership differs")
    for case in cases:
        row = bank[case["blind_id"]]
        P.require(set(row["experts"]) == P.eligible(case["q_type"], case["visual_condition"]),
                  "Fixture must supply every eligible cached candidate")
        originals = case["images"]
        labels = [image["label"] for image in originals]
        for expert, item in row["experts"].items():
            P.require(isinstance(item, dict) and set(item) == {
                "identity_sha256", "result", "images", "detector_statuses"}, "Invalid fixture cache item")
            P.reject_labels(item)
            P.require(item["identity_sha256"] == catalog[expert]["identity_sha256"],
                      "Fixture cache/catalog identity mismatch")
            P.validate_result(item["result"])
            P.require(isinstance(item["images"], list) and isinstance(item["detector_statuses"], list),
                      "Fixture cache views/statuses must be lists")
            if expert == V.TOP1_MODEL:
                P.require(bool(item["images"]) and all(image.get("role") == "predicted_box"
                          for image in item["images"])
                          and [image["label"] for image in item["images"]] == labels,
                          "Fixture TOP1 views must map one-to-one in original order")
                P.require(len(item["detector_statuses"]) == len(labels)
                          and all(isinstance(status, dict) and set(status) == {"original_label", "status"}
                                  and status["original_label"] == label and P.text(status["status"])
                                  for status, label in zip(item["detector_statuses"], labels)),
                          "Fixture TOP1 detector statuses differ from original labels")
                P.validate_images(originals + item["images"], [expert])
            else:
                P.require(item["images"] == [] and item["detector_statuses"] == [],
                          "Only fixture TOP1 may contain derived views/statuses")


def prepare(output_dir):
    output = Path(output_dir).expanduser().resolve()
    P.require(not output.is_relative_to(TEMPLATES.resolve()), "Choose an output outside templates/")
    planned = {}

    def add(relative, data):
        target = output / relative
        P.require(target not in planned or planned[target] == data, "Conflicting planned fixture file")
        planned[target] = data

    def relocate(value):
        if isinstance(value, list):
            return [relocate(item) for item in value]
        if not isinstance(value, dict):
            return value
        value = {key: relocate(item) for key, item in value.items()}
        if {"role", "label", "path", "sha256"} <= set(value):
            relative = Path(value["path"])
            P.require(not relative.is_absolute(), "Template image paths must be relative")
            source = (TEMPLATES / relative).resolve()
            P.require(source.is_relative_to(TEMPLATES.resolve()) and source.is_file(),
                      "Template image must exist inside templates/")
            data = source.read_bytes()
            P.require(hashlib.sha256(data).hexdigest() == value["sha256"], "Template image hash differs")
            add(relative, data)
            value["path"] = str(output / relative)
        return value

    docs = {name: P.read(TEMPLATES / name) for name in (
        "raw_cases.json", "expert_catalog.json", "expert_cache.json",
        "validation_report.json", "profiles.json", "scoring_only/labels.json")}
    P.require(docs["validation_report.json"].get("fixture_notice") == FIXTURE_NOTICE,
              "Missing explicit synthetic validation-report notice")
    report_bytes = (TEMPLATES / "validation_report.json").read_bytes()
    report_sha = hashlib.sha256(report_bytes).hexdigest()
    rebuilt = V.build_profiles(docs["validation_report.json"], report_sha256=report_sha,
                               expected_selection_cases=EXPECTED_SELECTION_CASES,
                               expected_nobox_cases=EXPECTED_NOBOX_CASES)
    P.require(rebuilt == docs["profiles.json"], "Prebuilt fixture profiles differ from their report")
    V.validate_profiles(docs["profiles.json"])
    relocated_cases = relocate(copy.deepcopy(docs["raw_cases.json"]))
    relocated_cache = relocate(copy.deepcopy(docs["expert_cache.json"]))

    # Validation reads image bytes, so validate against their source locations
    # before publishing. Image paths are excluded from each case identity.
    def source_paths(value):
        if isinstance(value, list):
            return [source_paths(item) for item in value]
        if not isinstance(value, dict):
            return value
        value = {key: source_paths(item) for key, item in value.items()}
        if {"role", "label", "path", "sha256"} <= set(value):
            relative = Path(value["path"]).relative_to(output)
            value["path"] = str((TEMPLATES / relative).resolve())
        return value

    checked_cases = source_paths(relocated_cases)
    cases = C._raw_cases(checked_cases, docs["profiles.json"])
    catalog = C._catalog(docs["expert_catalog.json"])
    validate_cache(source_paths(relocated_cache), cases, catalog)
    for source_case, relocated_case in zip(cases, relocated_cases["cases"]):
        P.require(P.case_identity(source_case) == P.case_identity(relocated_case),
                  "Relocation changed the question/options/original-pixel commitment")

    label_doc = docs["scoring_only/labels.json"]
    P.require(isinstance(label_doc, dict) and set(label_doc) == {"cases"}
              and isinstance(label_doc["cases"], list), "Invalid fixture scoring-label wrapper")
    label_ids = []
    for row in label_doc["cases"]:
        P.require(isinstance(row, dict) and set(row) == {"blind_id", "reference_option"}
                  and row["reference_option"] in tuple("ABCD"), "Invalid fixture scoring-label row")
        label_ids.append(row["blind_id"])
    P.require(len(label_ids) == len(set(label_ids))
              and set(label_ids) == {case["blind_id"] for case in cases}, "Fixture label membership differs")

    add(Path("raw_cases.json"), json_bytes(relocated_cases))
    add(Path("expert_cache.json"), json_bytes(relocated_cache))
    for name in ("expert_catalog.json", "validation_report.json", "profiles.json", "scoring_only/labels.json"):
        # Preserve the report bytes because its hash anchors profiles.json.
        add(Path(name), (TEMPLATES / name).read_bytes())
    add(Path("FIXTURE_NOTICE.txt"), (TEMPLATES / "FIXTURE_NOTICE.txt").read_bytes())
    file_hashes = {str(path.relative_to(output)): hashlib.sha256(data).hexdigest()
                   for path, data in sorted(planned.items())}
    manifest = {"fixture_notice": FIXTURE_NOTICE,
                "expert_cache_sha256": file_hashes["expert_cache.json"],
                "validation_report_sha256": report_sha,
                "files_sha256": file_hashes}
    add(Path("input_hashes.json"), json_bytes(manifest))

    # Preflight all destinations before creating any files. Atomic publishing
    # then also protects against another writer racing this check.
    for path, data in planned.items():
        P.require(not path.exists() or (path.is_file() and path.read_bytes() == data),
                  "Refusing overwrite: " + str(path))
    for path, data in sorted(planned.items()):
        P.publish_bytes(path, data)

    # Recheck the actual prepared files using the exact runtime validators.
    prepared_cases = C._raw_cases(P.read(output / "raw_cases.json"), P.read(output / "profiles.json"))
    validate_cache(P.read(output / "expert_cache.json"), prepared_cases, catalog)
    return {"files": [{"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                      for path in sorted(planned)]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Destination for self-contained synthetic example inputs and copied images")
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.output_dir), indent=2))


if __name__ == "__main__":
    main()
