"""Portable file handoff for a multimodal reviewer; no provider/model calls.

This is an explicit extraction/adaptation, not the frozen experiment runner.
Each case and stage is a fresh REST request; request-side image receipts do not prove model attention.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from .cts import profile_context
from .validation_profiles import BASE_MODELS, BIO_MODELS, TOP1_MODEL, STRATA, family, condition

PACKAGE = Path(__file__).resolve().parents[1]
AUDIT_FIELDS = {"blind_id", "action", "findings", "issue_type", "expert_id", "image_paths_supplied"}
FINAL_FIELDS = {"blind_id", "selected_option", "evidence_summary", "decision", "revision_reason",
                "consulted_expert_ids", "unresolved_issues", "image_paths_supplied"}
CASE_FIELDS = {"blind_id", "q_type", "visual_condition", "question", "options", "images",
               "proposal", "observed_history", "consulted_expert_ids"}
FORBIDDEN_KEYS = {"gold", "gold_answer", "reference_answer", "reference_option", "ground_truth",
                  "answer_key", "correct", "is_correct", "old_final", "final_prediction",
                  "old_audit", "scored_results", "test_accuracy"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                       separators=(",", ":")) + "\n").encode()


def case_identity(case):
    """Bind a cache entry to question/options and ordered ORIGINAL pixels."""
    value = {k: case[k] for k in ("q_type", "visual_condition", "question", "options")}
    value["original_images"] = [{k: im[k] for k in ("label", "sha256")}
                                for im in case["images"] if im["role"] == "original"]
    return hashlib.sha256(canonical(value)).hexdigest()


def publish_bytes(path, data):
    """Atomic create, or identical rerun; never replace a sealed artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == data, "Refusing overwrite: " + str(path))
        return
    fd, tmp = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            require(path.read_bytes() == data, "Concurrent artifact differs")
    finally:
        Path(tmp).unlink(missing_ok=True)


def publish(path, value):
    publish_bytes(path, canonical(value))


def reject_labels(value):
    """Known-key guard only; free text must still be curated by the data owner."""
    if isinstance(value, dict):
        require(not {str(k).casefold() for k in value} & FORBIDDEN_KEYS,
                "Label/old-answer field in reviewer input")
        for item in value.values():
            reject_labels(item)
    elif isinstance(value, list):
        for item in value:
            reject_labels(item)


def text(value, maximum=12000):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= maximum


def eligible(task, visual):
    require((task, visual) in STRATA, "Unknown task/condition")
    return (BASE_MODELS - BIO_MODELS if task == "img2size" else BASE_MODELS) | (
        {TOP1_MODEL} if visual == "nobox" else set())


def budget(task, visual, used, stage):
    require(stage in {"audit", "finalize"}, "Unknown stage")
    require(isinstance(used, list) and all(isinstance(x, str) for x in used), "Invalid expert list")
    require(len(used) == len(set(used)) <= 4 and len(set(used) & BIO_MODELS) <= 2,
            "Expert budget exceeds global4/Bio2")
    require(set(used) <= eligible(task, visual), "Ineligible expert in history")
    available = eligible(task, visual) - set(used)
    if len(used) >= 4:
        available = set()
    if len(set(used) & BIO_MODELS) >= 2:
        available -= BIO_MODELS
    return {"phase": stage, "consulted_expert_ids": list(used),
            "available_expert_ids": sorted(available) if stage == "audit" else [],
            "allowed_actions": ["retain", "revise"] + (["consult"] if available and stage == "audit" else []),
            "remaining_expert_consultations": 4 - len(used),
            "remaining_biomedclip_consultations": 2 - len(set(used) & BIO_MODELS),
            "max_additional_cached_consults": 1 if stage == "audit" else 0,
            "fresh_expert_calls": 0}


def validate_result(result):
    require(isinstance(result, dict) and set(result) == {"status", "prediction", "rationale"},
            "Expert result must contain status/prediction/rationale only")
    status, prediction = result["status"], result["prediction"]
    require(status in {"success", "model_error", "invalid_output", "error"}, "Unknown result status")
    require(prediction in tuple("ABCD") if status == "success" else prediction is None,
            "Invalid expert prediction/status")
    require(result["rationale"] is None or isinstance(result["rationale"], str), "Invalid rationale")


def validate_case(case):
    require(isinstance(case, dict) and set(case) == CASE_FIELDS, "Unexpected/missing case fields")
    reject_labels(case)
    require(isinstance(case["blind_id"], str) and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", case["blind_id"]),
            "Invalid anonymous ID")
    require(text(case["question"]) and isinstance(case["options"], dict)
            and set(case["options"]) == set("ABCD")
            and all(text(v) for v in case["options"].values()), "Four labeled options required")
    budget(case["q_type"], case["visual_condition"], case["consulted_expert_ids"], "audit")
    require(isinstance(case["observed_history"], list), "History must be a list")
    seen = []
    for event in case["observed_history"]:
        require(isinstance(event, dict) and event.get("phase") not in {"audit", "finalize"},
                "History must stop before the previous audit/final")
        if event.get("kind") == "expert_result":
            seen.append(event["expert_id"])
            validate_result(event["result"])
    require(seen == case["consulted_expert_ids"], "Expert order differs from actual history")
    proposal = case["proposal"]
    require(proposal is None or (isinstance(proposal, dict)
            and set(proposal) == {"action", "selected_option", "evidence_summary", "consulted_expert_ids",
                                  "unresolved_issues", "reason_to_stop"}
            and proposal["action"] == "propose" and proposal["selected_option"] in tuple("ABCD")
            and text(proposal["evidence_summary"]) and text(proposal["reason_to_stop"], 8000)
            and isinstance(proposal["unresolved_issues"], list) and len(proposal["unresolved_issues"]) <= 20
            and all(text(x) for x in proposal["unresolved_issues"])
            and proposal["consulted_expert_ids"] == case["consulted_expert_ids"]),
            "Proposal must be null or the original six-field comparison proposal")
    proposals = [e["output"] for e in case["observed_history"]
                 if e.get("kind") == "coordinator_phase" and str(e.get("phase", "")).startswith("compare_")
                 and isinstance(e.get("output"), dict) and e["output"].get("action") == "propose"]
    if proposal is not None:
        require(len(proposals) == 1 and proposals[0] == proposal,
                "Proposal differs from actual comparison event")
    else:
        require(not proposals, "Upstream failure cannot contain a successful proposal event")
    require(isinstance(case["images"], list) and bool(case["images"]), "Original images required")
    validate_images(case["images"], case["consulted_expert_ids"])


def validate_images(images, used):
    originals, derived = [], []
    require(isinstance(images, list), "Images must be an ordered list")
    for im in images:
        require(isinstance(im, dict) and set(im) == {"role", "label", "path", "sha256"},
                "Images require role/label/path/sha256")
        require(im["role"] in {"original", "predicted_box"} and text(im["label"], 1000), "Invalid image role/label")
        require(isinstance(im["path"], str) and Path(im["path"]).is_file()
                and im["sha256"] == sha(im["path"]), "Image content hash differs")
        (originals if im["role"] == "original" else derived).append(im)
    require(bool(originals), "All original images must be present")
    require(len({im["label"] for im in originals}) == len(originals), "Original labels must be unique")
    require(images == originals + derived, "Keep original order, then authorized derived order")
    require(not derived or TOP1_MODEL in used, "Predicted views not authorized by specialist consultation")
    require(not derived or [im["label"] for im in derived] == [im["label"] for im in originals],
            "Predicted views must map one-to-one to original labels/order")
    require(TOP1_MODEL not in used or bool(derived), "Consulted TOP1 evidence requires its view records")
    require(len({im["path"] for im in images}) == len(images), "Duplicate image path")


def stage_images(images, folder):
    staged = []
    for i, im in enumerate(images):
        source = Path(im["path"])
        target = (Path(folder) / ("image_%03d" % i + source.suffix)).resolve()
        require(sha(source) == im["sha256"], "Image changed before staging")
        publish_bytes(target, source.read_bytes())
        staged.append({**im, "path": str(target)})
    return staged


def pinned_files(root, paths):
    return {str(Path(p).relative_to(root)): sha(p) for p in paths}


def verify(root, receipt):
    value = read(Path(root) / receipt)
    for rel, expected in value["files_sha256"].items():
        require(sha(Path(root) / rel) == expected, "Frozen artifact changed: " + rel)
    return value


def write_jobs(root, stage, packets, job_size):
    jobs, paths = [], []
    for offset in range(0, len(packets), job_size):
        relative = "%s_jobs/job_%03d.json" % (stage, len(jobs))
        p = root / relative
        publish(p, {"cases": packets[offset:offset + job_size]})
        jobs.append(relative)
        paths.append(p)
    manifest = root / (stage + "_manifest.json")
    publish(manifest, {"jobs": jobs, "cases": len(packets)})
    return paths + [manifest]


def prepare_audits(cases_path, profiles_path, catalog_path, run_dir, cache_sha256, cts_on=True, job_size=1):
    require(type(job_size) is int and 1 <= job_size <= 25, "Job size must be 1..25")
    require(isinstance(cache_sha256, str) and re.fullmatch(r"[0-9a-f]{64}", cache_sha256),
            "Commit the fixed cache SHA-256 before the first audit")
    root = Path(run_dir).resolve()
    cases_doc, profiles, catalog = read(cases_path), read(profiles_path), read(catalog_path)
    require(isinstance(cases_doc, dict) and set(cases_doc) == {"cases"}
            and isinstance(cases_doc["cases"], list) and bool(cases_doc["cases"]), "Nonempty cases required")
    require(isinstance(catalog, list) and all(isinstance(r, dict) for r in catalog), "Invalid catalog")
    by_expert = {r["expert_id"]: r for r in catalog}
    require(len(by_expert) == len(catalog) and set(by_expert) == BASE_MODELS | {TOP1_MODEL}, "Catalog coverage differs")
    # Only explicit, nonempirical catalog metadata is allowed.
    allowed_catalog = {"expert_id", "family", "input_condition", "identity_sha256", "identity",
                       "model", "display_name", "pipeline_components", "allowed_roles", "checkpoint_label"}
    for expert, row in by_expert.items():
        require(set(row) <= allowed_catalog and row["family"] == family(expert)
                and row["input_condition"] == condition(expert), "Catalog identity mismatch")
        require(isinstance(row.get("identity"), dict) and set(row["identity"]) <= {
            "source_identity_sha256", "configured_model", "prompt_template_sha256",
            "generation_configuration_sha256", "model_variant", "prompt_policy_sha256",
            "checkpoint_identity_sha256", "detector_checkpoint_sha256"}, "Empirical or unknown catalog identity field")
    packets, failures, seen = [], [], set()
    for case in cases_doc["cases"]:
        validate_case(case)
        bid = case["blind_id"]
        require(bid not in seen, "Duplicate case ID")
        seen.add(bid)
        if case["proposal"] is None:
            failures.append({"blind_id": bid, "status": "upstream_failure", "selected_option": None})
            continue
        packet = copy.deepcopy(case)
        packet["case_identity_sha256"] = case_identity(case)
        packet["images"] = stage_images(case["images"], root / "audit_images" / bid)
        packet["matching_validation_profile"] = profile_context(profiles, case["q_type"], case["visual_condition"], cts_on)
        packet["eligible_expert_catalog"] = [by_expert[e] for e in sorted(eligible(case["q_type"], case["visual_condition"]))]
        packet["budget_state"] = budget(case["q_type"], case["visual_condition"], case["consulted_expert_ids"], "audit")
        packets.append(packet)
    publish(root / "upstream_failures.json", {"cases": failures})
    publish(root / "run_config.json", {"cts": "on" if cts_on else "off", "scope": len(seen),
            "job_size": job_size, "source_cases_sha256": sha(cases_path),
            "source_profiles_sha256": sha(profiles_path), "source_catalog_sha256": sha(catalog_path),
            "cache_sha256": cache_sha256,
            "preexisting_proposal_replay": True, "gold_access": False, "provider_calls": 0,
            "provider_calls_scope": "Preparation only; actual attempts are in API records and stage receipts"})
    for stage in ("audit", "finalize", "system"):
        publish_bytes(root / "instructions" / (stage + ".txt"), (PACKAGE / "prompts" / (stage + ".txt")).read_bytes())
    for stage in ("audit", "finalize"):
        publish_bytes(root / "instructions" / (stage + ".schema.json"), (PACKAGE / "schemas" / (stage + ".json")).read_bytes())
    paths = write_jobs(root, "audit", packets, job_size)
    paths += [root / "run_config.json", root / "upstream_failures.json"]
    if (root / "backend_config.json").is_file():
        paths.append(root / "backend_config.json")
    if (root / "implementation.json").is_file():
        paths.append(root / "implementation.json")
    paths += list((root / "instructions").glob("*"))
    paths += [Path(im["path"]) for p in packets for im in p["images"]]
    publish(root / "audit_materials.json", {"files_sha256": pinned_files(root, paths)})
    return {"scope": len(seen), "audit_cases": len(packets), "provider_calls": 0}


def validate_output(row, packet, stage):
    require(isinstance(row, dict) and row.get("blind_id") == packet["blind_id"], "Output has wrong ID")
    require(row.get("image_paths_supplied") == [im["path"] for im in packet["images"]],
            "Request image receipt differs from the supplied ordered images")
    # Request-side receipt: the bytes were in the constructed request; not proof of attention.
    error_status = "audit_error" if stage == "audit" else "finalization_error"
    if row.get("status") == error_status:
        fields = {"blind_id", "status", "error_type", "image_paths_supplied"}
        if stage == "finalize":
            fields.add("selected_option")
            require(row.get("selected_option") is None, "Failed final answer must be null")
        require(set(row) == fields and text(row["error_type"], 256), "Invalid failure record")
        return
    if stage == "audit":
        action = row.get("action")
        require(set(row) == AUDIT_FIELDS, "Invalid audit schema")
        require(action == "consult" or row["expert_id"] is None, "Non-consult expert_id must be null")
        require(action in packet["budget_state"]["allowed_actions"], "Audit action exceeds budget")
        require(text(row["findings"]) and text(row["issue_type"], 256), "Missing audit findings")
        if action == "consult":
            require(row["expert_id"] in packet["budget_state"]["available_expert_ids"], "Unavailable expert")
    else:
        require(set(row) == FINAL_FIELDS and row["selected_option"] in tuple("ABCD"), "Invalid final schema")
        changed = row["selected_option"] != packet["proposal"]["selected_option"]
        require(row["decision"] == ("revise" if changed else "retain"), "Decision must compare with proposal")
        require(text(row["evidence_summary"]), "Missing evidence summary")
        require(text(row["revision_reason"]) if changed else row["revision_reason"] is None, "Invalid revision reason")
        require(row["consulted_expert_ids"] == packet["budget_state"]["consulted_expert_ids"], "Expert list/order differs")
        require(isinstance(row["unresolved_issues"], list) and len(row["unresolved_issues"]) <= 20
                and all(text(x) for x in row["unresolved_issues"]), "Invalid unresolved issues")


def collect(root, stage):
    verify(root, "audit_materials.json")
    if stage == "finalize":
        verify(root, "audit_seal.json")
        verify(root, "finalize_materials.json")
    packets, rows, paths = {}, {}, []
    for rel in read(root / (stage + "_manifest.json"))["jobs"]:
        job_packets = read(root / rel)["cases"]
        local = {p["blind_id"]: p for p in job_packets}
        require(len(local) == len(job_packets) and not set(local) & set(packets), "Duplicate job membership")
        packets.update(local)
        output = root / (stage + "_outputs") / Path(rel).name
        doc = read(output)
        require(isinstance(doc, dict) and set(doc) == {"cases"} and isinstance(doc["cases"], list), "Bad output wrapper")
        current = set()
        require([r.get("blind_id") for r in doc["cases"]] == [p["blind_id"] for p in job_packets],
                "Entire job must finish in the original case order before global seal")
        for row in doc["cases"]:
            bid = row.get("blind_id")
            require(bid in local and bid not in current, "Unexpected/duplicate output ID")
            validate_output(row, local[bid], stage)
            rows[bid] = row
            current.add(bid)
        require(current == set(local), "Entire job must finish before global seal")
        paths.append(output)
    api_receipt = root / (stage + "_api_receipt.json")
    if api_receipt.exists():
        recorded = verify(root, api_receipt.name)
        paths += [root / name for name in recorded["files_sha256"]]
        paths.append(api_receipt)
    return packets, rows, paths


def seal_audits(run_dir):
    root = Path(run_dir).resolve()
    _, rows, paths = collect(root, "audit")
    out = root / "sealed_audits.json"
    publish(out, {"cases": [rows[k] for k in sorted(rows)]})
    publish(root / "audit_seal.json", {"files_sha256": pinned_files(root, paths + [out, root / "audit_materials.json"]),
            "all_audits_complete_before_cache_disclosure": True})
    return {"sealed_audits": len(rows), "provider_calls": 0}


def prepare_finals(run_dir, cache_path):
    root = Path(run_dir).resolve()
    verify(root, "audit_seal.json")  # Must pass BEFORE opening the unrevealed cache.
    packets, audits, _ = collect(root, "audit")
    require(sha(cache_path) == read(root / "run_config.json")["cache_sha256"], "Cache changed since audit freeze")
    cache = read(cache_path)
    require(isinstance(cache, dict) and set(cache) == {"cases"} and isinstance(cache["cases"], list), "Bad cache wrapper")
    cache_ids = [r["blind_id"] for r in cache["cases"]]
    require(len(cache_ids) == len(set(cache_ids)), "Duplicate cache ID")
    require(all(isinstance(r, dict) and set(r) == {"blind_id", "case_identity_sha256", "experts"}
                for r in cache["cases"]), "Cache case requires ID, case commitment and experts")
    bank = {r["blind_id"]: r for r in cache["cases"]}
    finals, reveals = [], []
    for bid, source in packets.items():
        packet = copy.deepcopy(source)
        audit = audits[bid]
        packet["audit"] = audit
        if audit.get("action") == "consult":
            expert = audit["expert_id"]
            require(bid in bank and expert in bank[bid]["experts"], "Requested fixed cache is absent; no new call fallback")
            require(bank[bid]["case_identity_sha256"] == packet["case_identity_sha256"], "Cached case identity differs")
            item = bank[bid]["experts"][expert]
            require(isinstance(item, dict) and set(item) == {"result", "images", "identity_sha256", "detector_statuses"}, "Invalid cache item")
            reject_labels(item)
            expected = next(r for r in packet["eligible_expert_catalog"] if r["expert_id"] == expert)
            require(item["identity_sha256"] == expected["identity_sha256"], "Cache expert identity differs")
            validate_result(item["result"])
            require(isinstance(item["images"], list), "Cached images must be a list")
            require(not item["images"] or expert == TOP1_MODEL, "Only declared specialist supplies derived views")
            require(expert != TOP1_MODEL or bool(item["images"]), "TOP1 result requires its authorized derived image records")
            require(isinstance(item["detector_statuses"], list), "Detector statuses must be a list")
            originals = [im for im in packet["images"] if im["role"] == "original"]
            if expert == TOP1_MODEL:
                labels = [im["label"] for im in originals]
                require([im["label"] for im in item["images"]] == labels, "TOP1 views must map one-to-one to original labels/order")
                require(len(item["detector_statuses"]) == len(labels)
                        and all(isinstance(s, dict) and set(s) == {"original_label", "status"}
                                and s["original_label"] == label and text(s["status"])
                                for s, label in zip(item["detector_statuses"], labels)), "TOP1 status mapping differs")
            else:
                require(not item["detector_statuses"], "Detector metadata belongs to TOP1 specialist only")
            packet["consulted_expert_ids"].append(expert)
            packet["observed_history"].append({"kind": "expert_result", "expert_id": expert,
                "evidence_mode": "fixed_cached_result", "result": copy.deepcopy(item["result"]),
                "detector_statuses": copy.deepcopy(item["detector_statuses"])})
            require(all(im["role"] == "predicted_box" for im in item["images"]), "Cached view role differs")
            packet["images"].extend(copy.deepcopy(item["images"]))
            reveals.append({"blind_id": bid, "expert_id": expert})
        validate_images(packet["images"], packet["consulted_expert_ids"])
        packet["budget_state"] = budget(packet["q_type"], packet["visual_condition"], packet["consulted_expert_ids"], "finalize")
        packet["images"] = stage_images(packet["images"], root / "finalize_images" / bid)
        finals.append(packet)  # Retain/revise/consult ALL receive a fresh final job.
    paths = write_jobs(root, "finalize", finals, read(root / "run_config.json")["job_size"])
    publish(root / "cache_disclosure.json", {"reveals": reveals, "cache_sha256": sha(cache_path), "provider_calls": 0})
    paths += [root / "cache_disclosure.json", root / "audit_seal.json"]
    paths += [Path(im["path"]) for p in finals for im in p["images"]]
    publish(root / "finalize_materials.json", {"files_sha256": pinned_files(root, paths)})
    return {"finalize_cases": len(finals), "cached_consults": len(reveals), "provider_calls": 0}


def seal_finals(run_dir):
    root = Path(run_dir).resolve()
    _, rows, paths = collect(root, "finalize")
    failures = read(root / "upstream_failures.json")["cases"]
    require(not {r["blind_id"] for r in failures} & set(rows), "Failure overlaps reviewed case")
    policy = [{"blind_id": k, "status": "success", **rows[k]} for k in sorted(rows)] + failures
    require(len(policy) == read(root / "run_config.json")["scope"], "Assigned denominator changed")
    out = root / "sealed_policy_outputs.json"
    publish(out, {"cases": sorted(policy, key=lambda r: r["blind_id"]), "gold_access": False})
    publish(root / "final_seal.json", {"files_sha256": pinned_files(root, paths + [out, root / "finalize_materials.json"]),
            "all_assigned_cases_retained": True, "scoring_included": False})
    return {"sealed_policy_cases": len(policy), "provider_calls": 0}
