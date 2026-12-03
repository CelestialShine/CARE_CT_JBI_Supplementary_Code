"""Single-case, single-stage execution; dry-run by default and no hidden retries."""
import copy
import hashlib
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from cts_arm import pipeline as P
from . import backends


CONFIG_FIELDS = {
    'provider', 'model', 'api_key_env', 'base_url', 'max_output_tokens',
    'reasoning_effort', 'thinking_level', 'temperature', 'seed',
    'candidate_count', 'media_resolution', 'timeout_seconds',
    'allow_insecure_localhost', 'top_p', 'image_detail', 'thinking_budget', 'top_k',
}
PARAMETER_FIELDS = CONFIG_FIELDS - {'provider', 'model', 'api_key_env', 'base_url', 'allow_insecure_localhost'}
OPENAI_FIELDS = {'reasoning_effort', 'image_detail'}
GEMINI_FIELDS = {'thinking_level', 'thinking_budget', 'top_k', 'seed', 'candidate_count', 'media_resolution'}


def validate_config(config):
    P.require(isinstance(config, dict) and set(config) <= CONFIG_FIELDS,
              'Backend config has unknown fields; credentials must use an environment variable')
    P.require(config.get('provider') in {'openai', 'gemini'}, 'Choose openai or gemini')
    P.require(P.text(config.get('model'), 200), 'A model/deployment ID is required')
    P.require(config['model'] == config['model'].strip(), 'Model ID must have no surrounding whitespace')
    P.require(not (set(config) & (GEMINI_FIELDS if config['provider'] == 'openai' else OPENAI_FIELDS)),
              'Parameter file contains fields for the other provider')
    config = copy.deepcopy(config)
    env = config.setdefault('api_key_env', 'OPENAI_API_KEY' if config['provider'] == 'openai' else 'GEMINI_API_KEY')
    P.require(isinstance(env, str) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', env),
              'api_key_env must be an environment variable NAME, never a credential value')
    for key in ['max_output_tokens', 'timeout_seconds']:
        if key in config:
            P.require(type(config[key]) is int and config[key] > 0, key + ' must be positive')
    if config.get('base_url'):
        u = urlsplit(config['base_url'])
        P.require(u.scheme and u.netloc and not (u.username or u.password or u.query or u.fragment),
                  'base_url must contain no credentials, query or fragment')
    return copy.deepcopy(config)


def prepare(cases, profiles, catalog, run_dir, cache_sha256, config_path, cts_on=True):
    config = validate_config(config_path if isinstance(config_path, dict) else P.read(config_path))
    P.publish(Path(run_dir).resolve() / 'backend_config.json', config)
    sources = [P.PACKAGE / 'run.py'] + sorted((P.PACKAGE / 'cts_arm').glob('*.py')) + sorted((P.PACKAGE / 'arm_api').glob('*.py'))
    P.publish(Path(run_dir).resolve() / 'implementation.json', {'files_sha256': {
        str(p.relative_to(P.PACKAGE)): P.sha(p) for p in sources}})
    return P.prepare_audits(cases, profiles, catalog, run_dir, cache_sha256, cts_on, 1)


def _packets(root, stage):
    P.require(stage in {'audit', 'finalize'}, 'Unknown stage')
    receipt = P.verify(root, 'audit_materials.json')
    P.require('backend_config.json' in receipt['files_sha256'], 'Backend config must be pinned at preparation')
    if (root / 'implementation.json').exists():
        for relative, expected in P.read(root / 'implementation.json')['files_sha256'].items():
            P.require(P.sha(P.PACKAGE / relative) == expected, 'Implementation changed since run preparation')
    if stage == 'finalize':
        P.verify(root, 'audit_seal.json')
        P.verify(root, 'finalize_materials.json')
    rows = []
    for relative in P.read(root / (stage + '_manifest.json'))['jobs']:
        job = P.read(root / relative)
        P.require(len(job['cases']) == 1, 'API jobs must contain exactly one case')
        rows.append((Path(relative).name, job['cases'][0]))
    P.require(len({p['blind_id'] for _, p in rows}) == len(rows), 'Duplicate stage membership')
    return rows


def _model_packet(packet):
    value = copy.deepcopy(packet)
    # The API receives actual image bytes. File paths remain local bookkeeping.
    value['images'] = [{k: im[k] for k in ('role', 'label', 'sha256')} for im in packet['images']]
    return value


def _request(root, config, packet, stage):
    system = (root / 'instructions/system.txt').read_text()
    template = (root / 'instructions' / (stage + '.txt')).read_text()
    P.require(template.count('{case_packet_json}') == 1, 'Stage prompt must have exactly one packet slot')
    user = template.replace('{case_packet_json}', json.dumps(_model_packet(packet), ensure_ascii=False, sort_keys=True))
    schema = P.read(root / 'instructions' / (stage + '.schema.json'))
    return backends.build_request(config, system, user, packet['images'], schema, stage)


def _judgment(raw, packet, stage):
    P.require(isinstance(raw, dict), 'Judgment must be a JSON object')
    fields = (P.AUDIT_FIELDS if stage == 'audit' else P.FINAL_FIELDS) - {'image_paths_supplied'}
    P.require(set(raw) == fields, 'Unexpected model output fields')
    row = {**raw, 'image_paths_supplied': [im['path'] for im in packet['images']]}
    P.validate_output(row, packet, stage)
    return row


def _failure(packet, stage, code):
    code = re.sub(r'[^A-Za-z0-9_.:-]', '_', str(code))[:200] or 'execution_error'
    row = {'blind_id': packet['blind_id'], 'status': 'audit_error' if stage == 'audit' else 'finalization_error',
           'error_type': code, 'image_paths_supplied': [im['path'] for im in packet['images']]}
    if stage == 'finalize':
        row['selected_option'] = None
    P.validate_output(row, packet, stage)
    return row


def infer_stage(run_dir, stage, live=False, sender=None):
    """Prepare requests, or execute exactly one attempt/case using an injected sender.

    sender is for offline tests; the public CLI never supplies it. Real calls
    require --live and the named credential environment variable. No chat or
    previous-response state is passed between cases or stages.
    """
    root = Path(run_dir).resolve()
    packets = _packets(root, stage)
    config = validate_config(P.read(root / 'backend_config.json'))
    if live and sender is None:
        P.require(bool(os.environ.get(config['api_key_env'])), 'Missing environment variable: ' + config['api_key_env'])
    lock = root / '.inference.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise ValueError('Another inference process or stale lock exists; see README before resuming') from None
    with os.fdopen(fd, 'w') as stream:
        stream.write(str(os.getpid()) + '\n')
    try:
        n_success = n_failure = n_resumed = n_attempts = 0
        all_paths = []
        for name, packet in packets:
            request = _request(root, config, packet, stage)
            # The authorization credential is never part of this request record.
            public_request = {k: request[k] for k in ('url', 'body', 'metadata') if k in request}
            request_path = root / 'api_requests' / stage / name
            P.publish(request_path, public_request)
            request_sha = P.sha(request_path)
            if not live:
                continue
            output = root / (stage + '_outputs') / name
            record = root / 'api_records' / stage / name
            attempt = root / 'api_attempts' / stage / name
            if record.exists():
                existing = P.read(record)
                P.require(existing['request_sha256'] == request_sha, 'Saved request identity changed')
                row = existing['output']
                P.validate_output(row, packet, stage)
                P.publish(output, {'cases': [row]})
                n_resumed += 1
            else:
                P.require(not output.exists(), 'Output without an API record; use a new run directory')
                if attempt.exists():
                    P.require(P.read(attempt)['request_sha256'] == request_sha, 'Interrupted attempt identity changed')
                    row = _failure(packet, stage, 'interrupted_attempt_unknown_delivery')
                    data = {'request_sha256': request_sha, 'output': row, 'provider_metadata': {},
                            'interrupted_attempt': True, 'new_provider_attempts': 0}
                else:
                    P.publish(attempt, {'request_sha256': request_sha, 'provider': config['provider'], 'model': config['model']})
                    data = {'request_sha256': request_sha, 'provider_metadata': {}, 'new_provider_attempts': 1}
                    n_attempts += 1
                    try:
                        received = (sender or backends.transport)(request, config.get('timeout_seconds', 300))
                        data['raw_response'] = received['raw']
                        data['http_status'] = received.get('status')
                        data['request_id'] = received.get('request_id')
                        extracted = backends.extract_response(config['provider'], received['raw'])
                        data['provider_metadata'] = extracted['metadata']
                        row = _judgment(extracted['judgment'], packet, stage)
                    except Exception as exc:
                        # Never echo exception text, headers or API response bodies into an error string.
                        safe = getattr(exc, 'code', None)
                        if type(getattr(exc, 'status', None)) is int:
                            data['http_status'] = exc.status
                        row = _failure(packet, stage, safe if isinstance(safe, str) else type(exc).__name__)
                    data['output'] = row
                P.publish(record, data)
                P.publish(output, {'cases': [row]})
            if 'status' in row:
                n_failure += 1
            else:
                n_success += 1
            all_paths += [request_path, record, attempt, output]
        if live:
            P.publish(root / (stage + '_api_receipt.json'), {
                'files_sha256': P.pinned_files(root, all_paths),
                'case_count': len(packets), 'successes': n_success, 'failures': n_failure,
                'independent_case_stage_requests': True, 'hidden_retry_or_repair_calls': 0})
        return {'stage': stage, 'live': live, 'cases': len(packets), 'successes': n_success,
                'failures': n_failure, 'new_provider_attempts': n_attempts,
                'resumed_outputs': n_resumed, 'dry_run_only': not live}
    finally:
        lock.unlink(missing_ok=True)
