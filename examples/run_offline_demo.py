#!/usr/bin/env python3
"""Run a SYNTHETIC, scripted pipeline demonstration; no AI or experimental results.

Only inputs created by prepare_inputs.py are accepted. Every judgment is
fabricated by this script. Network and credential access are blocked. The
internal live=True advances the file workflow with an injected mock sender;
this script has no --live option and cannot call a provider. Optional scores
describe these fictional responses only, after full inference sealing.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import sys
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arm_api import backends as B
from cts_arm import pipeline as P
from cts_arm import scoring as S
from cts_arm import workflow as W

NOTICE = "SYNTHETIC FIXTURE ONLY: all examples and statistics are fabricated; no medical data or model inference."


def json_after(text, marker):
    return json.JSONDecoder().raw_decode(text.split(marker, 1)[1].lstrip())[0]


def scripted_judgment(request):
    """Read only the currently disclosed request, never the fixed cache/labels."""
    provider, stage = request["metadata"]["provider"], request["metadata"]["stage"]
    body = request["body"]
    text = (body["input"][0]["content"][0]["text"] if provider == "openai"
            else body["contents"][0]["parts"][0]["text"])
    if stage in {"audit", "finalize"}:
        packet = json_after(text, "CASE_PACKET:\n")
        if stage == "audit":
            return {"blind_id": packet["blind_id"], "action": "retain",
                    "findings": "SYNTHETIC scripted retention; no image interpretation.",
                    "issue_type": "synthetic_demo", "expert_id": None}
        return {"blind_id": packet["blind_id"],
                "selected_option": packet["proposal"]["selected_option"],
                "evidence_summary": "SYNTHETIC scripted copy of the proposal.",
                "decision": "retain", "revision_reason": None,
                "consulted_expert_ids": packet["budget_state"]["consulted_expert_ids"],
                "unresolved_issues": []}
    budget = json_after(text, "BUDGET AND ALLOWED ACTIONS\n")
    if stage == "select_primary":
        available = budget["available_expert_ids"]
        return {"primary_expert_id": "gemini" if "gemini" in available else available[0],
                "selection_summary": "SYNTHETIC fixed demonstration choice.",
                "comparison_questions": []}
    history = json_after(text, "OBSERVED EVIDENCE AND PRIOR DECISIONS\n")
    predictions = [event["result"]["prediction"] for event in history
                   if event.get("kind") == "expert_result" and event["result"]["status"] == "success"]
    return {"action": "propose", "selected_option": predictions[0] if predictions else "A",
            "evidence_summary": "SYNTHETIC copy of the first revealed successful prediction.",
            "consulted_expert_ids": budget["consulted_expert_ids"], "unresolved_issues": [],
            "reason_to_stop": "SYNTHETIC scripted stop; no model judgment."}


def demo(inputs, run_dir, backend, score=False):
    inputs, root = Path(inputs).resolve(), Path(run_dir).resolve()
    P.require(not root.exists(), "Choose a new nonexistent --run-dir")
    P.require(not root.is_relative_to(inputs), "Keep the demo run outside the prepared inputs")
    manifest = P.read(inputs / "input_hashes.json")
    P.require(manifest.get("fixture_notice") == NOTICE, "Use prepared SYNTHETIC example inputs only")
    # Verify inference inputs, deliberately avoiding any scoring-label reads.
    for relative, expected in manifest["files_sha256"].items():
        path = (inputs / relative).resolve()
        P.require(path.is_relative_to(inputs), "Fixture manifest path escapes inputs")
        if path.is_relative_to(inputs / "scoring_only"):
            continue
        P.require(P.sha(path) == expected, "Prepared synthetic input hash differs: " + relative)
    score_path = root.parent / (root.name + "_SYNTHETIC_scores.json")
    P.require(not score or not score_path.exists(), "Synthetic score output already exists")
    guards, requests = {"network_attempts": 0, "credential_reads": 0}, []

    def blocked(kind):
        def fail(*args, **kwargs):
            guards[kind] += 1
            raise RuntimeError("SYNTHETIC demo blocked " + kind)
        return fail

    def sender(request, timeout):
        requests.append(request["metadata"]["stage"])
        row = scripted_judgment(request)
        if request["metadata"]["structured_decision_wrapper"]:
            row = {"decision": row}
        text = json.dumps(row)
        if request["metadata"]["provider"] == "openai":
            raw = {"id": "SYNTHETIC", "status": "completed", "output": [
                {"type": "message", "role": "assistant", "status": "completed",
                 "content": [{"type": "output_text", "text": text}]}]}
        else:
            raw = {"candidates": [{"finishReason": "STOP", "content": {
                "role": "model", "parts": [{"text": text}]}}]}
        return {"raw": raw, "status": 200, "request_id": "SYNTHETIC_SCRIPTED_RESPONSE"}

    provider = "openai" if backend == "gpt" else "gemini"
    config = {"provider": provider, "model": "SYNTHETIC_OFFLINE_MODEL",
              "api_key_env": "OPENAI_API_KEY" if backend == "gpt" else "GEMINI_API_KEY"}
    with ExitStack() as stack:
        for target, attribute, kind in ((B, "transport", "network_attempts"),
                (socket, "socket", "network_attempts"),
                (socket, "create_connection", "network_attempts"),
                (os, "getenv", "credential_reads"),
                (type(os.environ), "get", "credential_reads"),
                (type(os.environ), "__getitem__", "credential_reads")):
            stack.enter_context(patch.object(target, attribute, blocked(kind)))
        result = W.run_all(inputs / "raw_cases.json", inputs / "profiles.json",
                           inputs / "expert_catalog.json", inputs / "expert_cache.json",
                           root, config, live=True, sender=sender)
        verified = S.verify_completed_run(root / "arm")
        P.require(all(row["status"] == "success" for row in verified["outputs"]),
                  "Synthetic demonstration must complete every scripted case")
        P.require(not any(guards.values()), "Offline guard was triggered")
        scores = S.score(root / "arm", inputs / "scoring_only/labels.json", score_path) if score else None
    return {"synthetic_only": True, "notice": NOTICE, "model_inference": False,
            "network_calls": 0, **guards, "backend_envelope": backend,
            "scripted_requests": len(requests), "complete": result["complete"],
            "scope": result["scope"], "run_dir": str(root), "synthetic_score": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Prepared synthetic inputs directory")
    parser.add_argument("--run-dir", type=Path, required=True, help="A new synthetic run directory")
    parser.add_argument("--backend", choices=["gpt", "gemini"], required=True, help="Response envelope only; no API")
    parser.add_argument("--score", action="store_true", help="Score fictional responses after all ARM seals")
    args = parser.parse_args()
    print(json.dumps(demo(args.inputs, args.run_dir, args.backend, args.score), indent=2))


if __name__ == "__main__":
    main()
