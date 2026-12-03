"""Stateless REST adapters; only ``transport`` reads a credential or does I/O online.

Request schemas checked against official documentation on 2026-12-03:
https://developers.openai.com/api/reference/resources/responses/methods/create
https://developers.openai.com/api/docs/guides/structured-outputs
https://ai.google.dev/api/generate-content

No SDK, conversation, tools, implicit retries, redirect following, or model calls
occur on import. Business/schema validation of the extracted judgment is the
orchestrator's responsibility. Backend errors deliberately omit remote messages,
request bodies, URLs, paths, and credential values.
"""
from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import urllib.error
import urllib.parse
import urllib.request


_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}\Z")
_MAX_RESPONSE_BYTES = 32 * 1024 * 1024
_PROVIDERS = {"openai", "gemini"}
_STAGES = {"select_primary", "compare_1", "compare_2", "compare_3", "compare_4", "audit", "finalize"}


class BackendError(RuntimeError):
    """A safe, short failure code; never a provider's free-form error message."""

    def __init__(self, code: str, status: int | None = None):
        self.code = code
        self.status = status
        super().__init__(code if status is None else f"{code} (HTTP {status})")


def _fail(code: str) -> None:
    raise BackendError(code)


def _string(value, code: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(code)
    return value


def _positive_int(value, code: str) -> int:
    if type(value) is not int or value <= 0:
        _fail(code)
    return value


def _finite_number(value, code: str, minimum=None, maximum=None):
    if type(value) not in (int, float):
        _fail(code)
    try:
        if not math.isfinite(value):
            _fail(code)
    except OverflowError:
        raise BackendError(code) from None
    if minimum is not None and value < minimum:
        _fail(code)
    if maximum is not None and value > maximum:
        _fail(code)
    return value


def _parameter_string(value, code: str) -> str:
    value = _string(value, code)
    if value != value.strip() or any(ord(c) < 32 for c in value):
        _fail(code)
    return value


def _provider(value) -> str:
    if not isinstance(value, str) or value not in _PROVIDERS:
        _fail("unsupported_provider")
    return value


def _localhost(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validated_url(value, allow_localhost: bool) -> str:
    if not isinstance(value, str) or any(ord(c) <= 32 for c in value):
        _fail("invalid_url")
    try:
        parsed = urllib.parse.urlsplit(value)
        host = parsed.hostname
        parsed.port  # Validate the port without echoing invalid input.
        if not host or parsed.username is not None or parsed.password is not None:
            _fail("invalid_url")
        if parsed.query or parsed.fragment:
            _fail("url_query_or_fragment_forbidden")
        if parsed.scheme != "https" and not (
            parsed.scheme == "http" and allow_localhost is True and _localhost(host)
        ):
            _fail("https_required")
    except (ValueError, TypeError):
        raise BackendError("invalid_url") from None
    return value.rstrip("/")


def _json_copy(value, code: str):
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise BackendError(code) from None


def _mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    _fail("unsupported_image_type")


def _image_parts(images: list[dict]) -> list[dict]:
    if not isinstance(images, list):
        _fail("invalid_images")
    result = []
    for item in images:
        if not isinstance(item, dict):
            _fail("invalid_image_record")
        label = _string(item.get("label"), "invalid_image_label")
        role = _string(item.get("role"), "invalid_image_role")
        expected = item.get("sha256")
        if not isinstance(expected, str) or not _SHA256.fullmatch(expected):
            _fail("invalid_image_sha256")
        try:
            data = Path(item["path"]).read_bytes()
        except (KeyError, OSError, TypeError, ValueError):
            raise BackendError("image_read_failed") from None
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected.lower():
            _fail("image_sha256_mismatch")
        result.append({"label": label, "role": role, "sha256": digest,
                       "mime_type": _mime(data),
                       "data": base64.b64encode(data).decode("ascii")})
    return result


def build_request(config: dict, system: str, user_text: str,
                  images: list[dict], schema: dict, stage: str) -> dict:
    """Build a JSON-safe request without reading any environment credential.

    ``base_url`` is the provider API base (OpenAI normally ends in /v1;
    Gemini in /v1beta). A bare OpenAI origin receives /v1 automatically.
    Only an explicitly enabled loopback mock may use HTTP. The model is always
    caller-supplied. Inference settings are omitted unless supplied by the caller;
    model-specific names and supported setting values are left to the provider.
    """
    if not isinstance(config, dict):
        _fail("invalid_config")
    provider = _provider(config.get("provider"))
    model = _string(config.get("model"), "model_required")
    if model != model.strip() or any(ord(c) < 32 for c in model):
        _fail("invalid_model")
    if not isinstance(stage, str) or stage not in _STAGES:
        _fail("unsupported_stage")
    _string(system, "system_required")
    _string(user_text, "user_text_required")
    if not isinstance(schema, dict):
        _fail("invalid_schema")
    schema = _json_copy(schema, "invalid_schema")
    # Responses requires an object at the schema root. Coordinator comparison
    # is a union of consult/propose objects; keep that union inside one field.
    # Both providers receive the same wrapper and parsing returns its decision.
    wrapped_decision = "anyOf" in schema
    if wrapped_decision:
        definitions = schema.pop("$defs", None)
        schema = {"type": "object", "properties": {"decision": schema},
                  "required": ["decision"], "additionalProperties": False}
        if definitions is not None:
            schema["$defs"] = definitions
    env = config.get("api_key_env", "OPENAI_API_KEY" if provider == "openai" else "GEMINI_API_KEY")
    if not isinstance(env, str) or not _ENV_NAME.fullmatch(env):
        _fail("invalid_api_key_env_name")
    # A credential value or arbitrary auth-header override is never accepted.
    if any(k in config for k in ("api_key", "token", "authorization", "headers")):
        _fail("credential_values_forbidden_in_config")
    allow_http = config.get("allow_insecure_localhost", False)
    if type(allow_http) is not bool:
        _fail("invalid_localhost_policy")
    default_base = "https://api.openai.com/v1" if provider == "openai" else "https://generativelanguage.googleapis.com/v1beta"
    base = _validated_url(config.get("base_url", default_base), allow_http)
    effective = {}
    if "max_output_tokens" in config:
        effective["max_output_tokens"] = _positive_int(config["max_output_tokens"], "invalid_max_output_tokens")
    if "temperature" in config:
        effective["temperature"] = _finite_number(config["temperature"], "invalid_temperature", minimum=0)
    if "top_p" in config:
        effective["top_p"] = _finite_number(config["top_p"], "invalid_top_p", minimum=0, maximum=1)
    encoded = _image_parts(images)
    public_images = [{k: v for k, v in im.items() if k != "data"} for im in encoded]

    if provider == "openai":
        if urllib.parse.urlsplit(base).path in ("", "/"):
            base += "/v1"
        url = base + "/responses"
        if "reasoning_effort" in config:
            effective["reasoning_effort"] = _parameter_string(config["reasoning_effort"], "invalid_openai_reasoning_effort")
        if "image_detail" in config:
            effective["image_detail"] = _parameter_string(config["image_detail"], "invalid_openai_image_detail")
        content = [{"type": "input_text", "text": user_text}]
        for im in encoded:
            image = {"type": "input_image", "image_url": f"data:{im['mime_type']};base64,{im['data']}"}
            if "image_detail" in effective:
                image["detail"] = effective["image_detail"]
            content.extend([
                {"type": "input_text", "text": im["label"]},
                image,
            ])
        body = {"model": model, "instructions": system,
                "input": [{"role": "user", "content": content}],
                "text": {"format": {"type": "json_schema", "name": f"arm_{stage}",
                                    "strict": True, "schema": schema}}, "store": False}
        for name in ("max_output_tokens", "temperature", "top_p"):
            if name in effective:
                body[name] = effective[name]
        if "reasoning_effort" in effective:
            body["reasoning"] = {"effort": effective["reasoning_effort"]}
        auth = {"env": env, "header": "Authorization", "prefix": "Bearer "}
    else:
        name = model[7:] if model.startswith("models/") else model
        _string(name, "invalid_model")
        url = base + "/models/" + urllib.parse.quote(name, safe="-_.") + ":generateContent"
        for name in ("thinking_level", "media_resolution"):
            if name in config:
                effective[name] = _parameter_string(config[name], f"invalid_gemini_{name}")
        if "thinking_budget" in config:
            budget = config["thinking_budget"]
            if type(budget) is not int or budget < -1:
                _fail("invalid_gemini_thinking_budget")
            effective["thinking_budget"] = budget
        if "thinking_level" in effective and "thinking_budget" in effective:
            _fail("gemini_thinking_options_conflict")
        if "seed" in config:
            seed = config["seed"]
            if type(seed) is not int or not -(2 ** 31) <= seed < 2 ** 31:
                _fail("invalid_gemini_seed")
            effective["seed"] = seed
        if "candidate_count" in config:
            # ARM consumes exactly one judgment. This is an explicit caller
            # option, never a silently inserted generation preference.
            if type(config["candidate_count"]) is not int or config["candidate_count"] != 1:
                _fail("gemini_requires_one_candidate")
            effective["candidate_count"] = config["candidate_count"]
        if "top_k" in config:
            effective["top_k"] = _positive_int(config["top_k"], "invalid_gemini_top_k")
        parts = [{"text": user_text}]
        for im in encoded:
            parts.extend([{"text": im["label"]},
                          {"inlineData": {"mimeType": im["mime_type"], "data": im["data"]}}])
        generation = {"responseMimeType": "application/json", "responseJsonSchema": schema}
        for name, field in (("temperature", "temperature"), ("top_p", "topP"),
                            ("top_k", "topK"), ("seed", "seed"),
                            ("max_output_tokens", "maxOutputTokens"),
                            ("candidate_count", "candidateCount"),
                            ("media_resolution", "mediaResolution")):
            if name in effective:
                generation[field] = effective[name]
        thinking = {}
        for name, field in (("thinking_level", "thinkingLevel"),
                            ("thinking_budget", "thinkingBudget")):
            if name in effective:
                thinking[field] = effective[name]
        if thinking:
            generation["thinkingConfig"] = thinking
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": generation}
        auth = {"env": env, "header": "x-goog-api-key", "prefix": ""}
    return {"url": _validated_url(url, allow_http), "body": body, "auth": auth,
            "metadata": {"provider": provider, "model": model, "stage": stage,
                         "effective_settings": effective, "images": public_images,
                         "allow_insecure_localhost": allow_http,
                         "structured_decision_wrapper": wrapped_decision}}


def _no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_json_key")
        result[key] = value
    return result


def _invalid_constant(_value):
    raise ValueError("nonfinite_json_value")


def _json_object(text: str, code: str) -> dict:
    try:
        value = json.loads(text, object_pairs_hook=_no_duplicates,
                           parse_constant=_invalid_constant)
    except (ValueError, TypeError, RecursionError):
        raise BackendError(code) from None
    if not isinstance(value, dict):
        _fail(code)
    return value


def _identifier(value):
    return value if isinstance(value, str) and len(value) <= 512 and not any(ord(c) < 32 for c in value) else None


def _numeric_usage(value):
    """Keep numeric usage counters, never arbitrary provider strings/messages."""
    if value is None or type(value) in (int, bool):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _numeric_usage(v) for k, v in value.items()
                if isinstance(k, str) and isinstance(v, (dict, list, int, float, bool))}
    if isinstance(value, list):
        return [_numeric_usage(v) for v in value if isinstance(v, (dict, list, int, float, bool))]
    return None


def _blocked(ratings) -> bool:
    return isinstance(ratings, list) and any(isinstance(x, dict) and x.get("blocked") is True for x in ratings)


def extract_response(provider: str, raw: dict) -> dict:
    """Accept only complete, non-refusal JSON objects; do not repair outputs.

    ``response_id`` comes from the API JSON. The HTTP request ID is returned by
    ``transport`` separately; ``request_id`` here is populated only if the JSON
    itself supplies a request-id field. Thought/reasoning text is never parsed.
    """
    provider = _provider(provider)
    if not isinstance(raw, dict):
        _fail("invalid_provider_response")
    if raw.get("error") is not None:
        _fail("provider_error_response")
    texts = []
    if provider == "openai":
        if raw.get("status") != "completed" or raw.get("incomplete_details") is not None:
            _fail("openai_response_not_completed")
        if raw.get("refusal"):
            _fail("openai_refusal")
        output = raw.get("output")
        if not isinstance(output, list):
            _fail("invalid_openai_output")
        for item in output:
            if not isinstance(item, dict):
                _fail("invalid_openai_output")
            if item.get("type") == "reasoning":
                continue
            if item.get("type") == "refusal" or item.get("refusal"):
                _fail("openai_refusal")
            if item.get("type") != "message" or item.get("role", "assistant") != "assistant":
                _fail("unexpected_openai_output")
            if item.get("status", "completed") != "completed":
                _fail("openai_message_not_completed")
            if not isinstance(item.get("content"), list):
                _fail("invalid_openai_content")
            for part in item["content"]:
                if not isinstance(part, dict):
                    _fail("invalid_openai_content")
                if part.get("type") == "refusal" or part.get("refusal"):
                    _fail("openai_refusal")
                if part.get("type") != "output_text" or not isinstance(part.get("text"), str):
                    _fail("unexpected_openai_content")
                texts.append(part["text"])
        metadata = {"provider": provider, "response_id": _identifier(raw.get("id")),
                    "request_id": _identifier(raw.get("request_id")),
                    "model_version": _identifier(raw.get("model")),
                    "finish_reason": "completed", "status": "completed",
                    "usage": _numeric_usage(raw.get("usage"))}
    else:
        feedback = raw.get("promptFeedback") or {}
        if not isinstance(feedback, dict):
            _fail("invalid_gemini_prompt_feedback")
        if feedback.get("blockReason") not in (None, "", "BLOCK_REASON_UNSPECIFIED") or _blocked(feedback.get("safetyRatings")):
            _fail("gemini_prompt_blocked")
        candidates = raw.get("candidates")
        if not isinstance(candidates, list) or len(candidates) != 1 or not isinstance(candidates[0], dict):
            _fail("gemini_requires_one_response_candidate")
        candidate = candidates[0]
        if candidate.get("finishReason") != "STOP":
            _fail("gemini_response_not_stopped")
        if _blocked(candidate.get("safetyRatings")):
            _fail("gemini_candidate_blocked")
        content = candidate.get("content")
        if not isinstance(content, dict) or content.get("role", "model") != "model" or not isinstance(content.get("parts"), list):
            _fail("invalid_gemini_content")
        for part in content["parts"]:
            if not isinstance(part, dict):
                _fail("invalid_gemini_content")
            if part.get("thought"):
                continue
            if not isinstance(part.get("text"), str):
                _fail("unexpected_gemini_content")
            texts.append(part["text"])
        metadata = {"provider": provider, "response_id": _identifier(raw.get("responseId")),
                    "request_id": _identifier(raw.get("requestId")),
                    "model_version": _identifier(raw.get("modelVersion")),
                    "finish_reason": "STOP", "status": "completed",
                    "usage": _numeric_usage(raw.get("usageMetadata"))}
    if not texts or not "".join(texts).strip():
        _fail("empty_model_output")
    judgment = _json_object("".join(texts), "invalid_judgment_json")
    if set(judgment) == {"decision"} and isinstance(judgment["decision"], dict):
        judgment = judgment["decision"]
    return {"judgment": judgment, "metadata": metadata}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def transport(request: dict, timeout_seconds: float) -> dict:
    """Perform exactly one urllib POST; callers must explicitly invoke this.

    Credentials are fetched only here and only by the declared environment name.
    Error response bodies and arbitrary exception messages are never exposed.
    Ambient proxy settings are disabled; an explicit HTTPS base URL can identify
    an institution's chosen API gateway instead.
    """
    if type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        _fail("invalid_timeout")
    if not isinstance(request, dict) or not isinstance(request.get("metadata"), dict):
        _fail("invalid_transport_request")
    allow_http = request["metadata"].get("allow_insecure_localhost") is True
    url = _validated_url(request.get("url"), allow_http)
    auth = request.get("auth")
    if not isinstance(auth, dict) or set(auth) != {"env", "header", "prefix"}:
        _fail("invalid_auth_descriptor")
    env, header, prefix = auth["env"], auth["header"], auth["prefix"]
    if not isinstance(env, str) or not _ENV_NAME.fullmatch(env):
        _fail("invalid_api_key_env_name")
    if not isinstance(header, str) or not isinstance(prefix, str) or (header, prefix) not in {("Authorization", "Bearer "), ("x-goog-api-key", "")}:
        _fail("invalid_auth_descriptor")
    token = os.environ.get(env)
    if not token or not token.strip():
        _fail("credential_not_configured")
    if any(ord(c) < 32 for c in token):
        _fail("invalid_credential_format")
    if not isinstance(request.get("body"), dict):
        _fail("invalid_request_body")
    try:
        data = json.dumps(request["body"], ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, TypeError, OverflowError, RecursionError):
        raise BackendError("invalid_request_body") from None
    try:
        req = urllib.request.Request(url, data=data, method="POST", headers={
            "Content-Type": "application/json", "Accept": "application/json",
            header: prefix + token.strip(),
        })
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        with opener.open(req, timeout=float(timeout_seconds)) as response:
            status = response.status
            if type(status) is not int or not 200 <= status < 300:
                raise BackendError("http_error", status if type(status) is int else None)
            request_id = None
            for name in ("x-request-id", "X-Request-ID", "x-goog-request-id", "X-Goog-Request-Id", "request-id"):
                request_id = _identifier(response.headers.get(name))
                if request_id:
                    break
            payload = response.read(_MAX_RESPONSE_BYTES + 1)
            if len(payload) > _MAX_RESPONSE_BYTES:
                _fail("provider_response_too_large")
        try:
            raw = _json_object(payload.decode("utf-8"), "invalid_provider_json")
        except UnicodeError:
            raise BackendError("invalid_provider_json") from None
        return {"raw": raw, "status": status, "request_id": request_id}
    except urllib.error.HTTPError as error:
        status = error.code if type(error.code) is int else None
        try:
            error.close()
        except Exception:
            pass
        raise BackendError("http_error", status) from None
    except BackendError:
        raise
    except Exception:
        raise BackendError("transport_error") from None
