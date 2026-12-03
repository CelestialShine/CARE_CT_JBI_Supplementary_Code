"""Portable upstream ARM selection/comparison over a caller-owned fixed cache.

Only ``coordinate(..., live=True)`` can invoke the provider transport. Every
phase is one independent request and one durable attempt, without retries.
Partial runs are deliberately not resumable: an interrupted delivery may have
been paid for. Completed sealed proposals can be authenticated and reused.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re

from arm_api import backends as B
from arm_api import execution as E
from . import pipeline as P
from .cts import profile_context
from . import validation_profiles as V

PHASES = ('select_primary', 'compare_1', 'compare_2', 'compare_3', 'compare_4')
CATALOG_FIELDS = {'expert_id', 'family', 'input_condition', 'identity_sha256', 'identity',
                  'model', 'display_name', 'pipeline_components', 'allowed_roles', 'checkpoint_label'}
IDENTITY_FIELDS = {'source_identity_sha256', 'configured_model', 'prompt_template_sha256',
                   'generation_configuration_sha256', 'model_variant', 'prompt_policy_sha256',
                   'checkpoint_identity_sha256', 'detector_checkpoint_sha256'}
_SHA = re.compile(r'[0-9a-f]{64}\Z')


def _strict_json(path):
    def pairs(items):
        value = {}
        for key, item in items:
            P.require(key not in value, 'Duplicate JSON key in coordinator input')
            value[key] = item
        return value

    def constant(_value):
        raise ValueError('Nonfinite JSON value in coordinator input')

    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=pairs,
                      parse_constant=constant)


def _sha_value(value):
    return isinstance(value, str) and bool(_SHA.fullmatch(value))


def _safe_error(exc):
    code = getattr(exc, 'code', None)
    code = code if isinstance(code, str) else type(exc).__name__
    return re.sub(r'[^A-Za-z0-9_.:-]', '_', code)[:200] or 'coordinator_error'


def _catalog(rows):
    P.require(isinstance(rows, list) and all(isinstance(r, dict) for r in rows), 'Invalid expert catalog')
    P.reject_labels(rows)
    result = {}
    for row in rows:
        P.require(set(row) <= CATALOG_FIELDS and {'expert_id', 'family', 'input_condition',
                  'identity_sha256', 'identity'} <= set(row), 'Catalog requires explicit expert identities')
        expert = row['expert_id']
        P.require(isinstance(expert, str) and expert in V.MODELS and expert not in result,
                  'Duplicate or unknown catalog expert')
        P.require(row['family'] == V.family(expert) and row['input_condition'] == V.condition(expert)
                  and _sha_value(row['identity_sha256']), 'Catalog expert identity mismatch')
        identity = row['identity']
        P.require(isinstance(identity, dict) and set(identity) <= IDENTITY_FIELDS,
                  'Empirical or unknown catalog identity field')
        for key, value in identity.items():
            P.require(_sha_value(value) if key.endswith('_sha256') else P.text(value, 2000),
                      'Invalid catalog identity value')
        if 'source_identity_sha256' in identity:
            P.require(identity['source_identity_sha256'] == row['identity_sha256'],
                      'Catalog source identity commitment differs')
        for key in ('model', 'display_name', 'checkpoint_label'):
            if key in row:
                P.require(P.text(row[key], 2000), 'Invalid catalog description')
        for key in ('pipeline_components', 'allowed_roles'):
            if key in row:
                P.require(isinstance(row[key], list) and all(P.text(v, 2000) for v in row[key]),
                          'Invalid catalog component/role list')
        result[expert] = copy.deepcopy(row)
    P.require(set(result) == V.MODELS, 'Catalog must cover all six exact expert identities')
    return result


def _raw_cases(document, profiles):
    P.require(isinstance(document, dict) and set(document) == {'cases'}
              and isinstance(document['cases'], list) and bool(document['cases']), 'Nonempty cases required')
    ids, identities = set(), set()
    for case in document['cases']:
        P.validate_case(case)
        P.require(case['proposal'] is None and case['observed_history'] == []
                  and case['consulted_expert_ids'] == [], 'Coordinator requires raw cases without prior decisions')
        P.require(all(im['role'] == 'original' for im in case['images']),
                  'Raw cases may contain original images only')
        bid, identity = case['blind_id'], P.case_identity(case)
        P.require(bid.casefold() not in ids and identity not in identities,
                  'Duplicate case ID or case identity')
        ids.add(bid.casefold())
        identities.add(identity)
        # Validate and match the caller's profile even when empirical values are withheld.
        profile_context(profiles, case['q_type'], case['visual_condition'], False)
    return document['cases']


def _cache(document, cases):
    P.require(isinstance(document, dict) and set(document) == {'cases'}
              and isinstance(document['cases'], list), 'Invalid fixed cache wrapper')
    P.reject_labels(document)
    cases_by_id = {c['blind_id']: c for c in cases}
    bank, normalized = {}, set()
    for row in document['cases']:
        P.require(isinstance(row, dict) and set(row) == {'blind_id', 'case_identity_sha256', 'experts'},
                  'Cache case requires ID, case commitment and experts')
        bid = row['blind_id']
        P.require(isinstance(bid, str) and bid.casefold() not in normalized
                  and _sha_value(row['case_identity_sha256']) and isinstance(row['experts'], dict),
                  'Invalid/duplicate cache case identity')
        P.require(set(row['experts']) <= V.MODELS, 'Unknown cached expert identity')
        normalized.add(bid.casefold())
        if bid in cases_by_id:
            P.require(row['case_identity_sha256'] == P.case_identity(cases_by_id[bid]),
                      'Cached case/question/options/original-pixel identity differs')
        bank[bid] = row
    # The cache may cover a larger cohort. Absent selected evidence is a case failure.
    return bank


def budget_state(case, phase):
    """Reuse the downstream global4/Bio2 and task/visual eligibility rules."""
    P.require(phase in PHASES, 'Unknown coordinator phase')
    state = P.budget(case['q_type'], case['visual_condition'], case['consulted_expert_ids'], 'audit')
    available = state['available_expert_ids']
    actions = ['select_primary'] if phase == 'select_primary' else (
        (['consult'] if available and phase != 'compare_4' else []) + ['propose'])
    return {**state, 'phase': 'select_primary' if phase == 'select_primary' else 'compare_or_propose',
            'phase_id': phase, 'allowed_actions': actions,
            'max_additional_cached_consults': 1 if 'consult' in actions or phase == 'select_primary' else 0,
            'max_new_coordinator_calls': 5, 'expert_identity_unit': 'exact_expert_id_not_family',
            'evidence_mode': 'authenticated_fixed_cached_results_no_fresh_targeted_expert_analysis'}


def validate_decision(value, case, phase):
    """Local source-schema and actual-history validation; no schema dependency."""
    P.require(isinstance(value, dict), 'Coordinator judgment must be an object')
    P.reject_labels(value)
    state = budget_state(case, phase)
    if phase == 'select_primary':
        P.require(set(value) == {'primary_expert_id', 'selection_summary', 'comparison_questions'},
                  'Invalid primary-selection fields')
        P.require(not case['observed_history'] and not case['consulted_expert_ids']
                  and value['primary_expert_id'] in state['available_expert_ids'],
                  'Primary must be eligible before any expert evidence')
        P.require(P.text(value['selection_summary'], 8000), 'Missing primary-selection summary')
        questions = value['comparison_questions']
        P.require(isinstance(questions, list) and len(questions) <= 20
                  and all(P.text(x) for x in questions), 'Invalid comparison questions')
    elif value.get('action') == 'consult':
        P.require(set(value) == {'action', 'expert_id', 'issue_to_resolve', 'selection_summary'},
                  'Invalid consultation fields')
        P.require('consult' in state['allowed_actions'] and value['expert_id'] in state['available_expert_ids'],
                  'Consultation is unavailable, repeated, ineligible or over budget')
        P.require(P.text(value['issue_to_resolve'], 8000) and P.text(value['selection_summary'], 8000),
                  'Consultation requires an issue and selection summary')
    else:
        P.require(set(value) == {'action', 'selected_option', 'evidence_summary', 'consulted_expert_ids',
                                  'unresolved_issues', 'reason_to_stop'}
                  and value.get('action') == 'propose' and 'propose' in state['allowed_actions'],
                  'Invalid proposal fields/action')
        P.require(value['selected_option'] in tuple('ABCD') and P.text(value['evidence_summary'])
                  and P.text(value['reason_to_stop'], 8000), 'Invalid proposal option/evidence/reason')
        P.require(value['consulted_expert_ids'] == case['consulted_expert_ids'],
                  'Proposal claimed an unobserved or reordered expert history')
        issues = value['unresolved_issues']
        P.require(isinstance(issues, list) and len(issues) <= 20 and all(P.text(x) for x in issues),
                  'Invalid proposal unresolved issues')
    return copy.deepcopy(value)


def _source_files(paths, bank):
    files = {str(p.resolve()): P.sha(p) for p in paths}
    # Commit existing derived bytes before any choice. Invalid/missing selected
    # views are rejected on reveal, while unselected outputs never enter a prompt.
    for row in bank.values():
        for item in row['experts'].values():
            if not isinstance(item, dict) or not isinstance(item.get('images'), list):
                continue
            for image in item['images']:
                if isinstance(image, dict) and isinstance(image.get('path'), str):
                    path = Path(image['path'])
                    if path.is_file():
                        files[str(path.resolve())] = P.sha(path)
    return files


def _assert_sources(freeze):
    for path, expected in freeze['source_files_sha256'].items():
        P.require(Path(path).is_file() and P.sha(path) == expected,
                  'Coordinator source bytes changed after freeze')


def _request(root, config, case, profiles, catalog, phase, enabled):
    P.validate_case(case)
    prompts = P.read(root / 'instructions/coordinator_phases.json')
    kind = 'select_primary' if phase == 'select_primary' else 'compare_or_propose'
    values = {'q_type': case['q_type'], 'visual_condition': case['visual_condition'],
              'question': case['question'], **{'option_' + k: case['options'][k] for k in 'ABCD'},
              'matching_validation_profile_json': json.dumps(profile_context(
                  profiles, case['q_type'], case['visual_condition'], enabled), ensure_ascii=False, sort_keys=True),
              'expert_catalog_json': json.dumps([catalog[e] for e in sorted(P.eligible(
                  case['q_type'], case['visual_condition']))], ensure_ascii=False, sort_keys=True),
              'budget_state_json': json.dumps(budget_state(case, phase), ensure_ascii=False, sort_keys=True),
              'observed_history_json': json.dumps(case['observed_history'], ensure_ascii=False, sort_keys=True)}
    user = prompts[kind] + '\n\n' + prompts['shared_input'].format(**values)
    user += '\n\nORIGINAL IMAGES (always retained):\n' + '\n'.join(
        im['label'] for im in case['images'] if im['role'] == 'original')
    if V.TOP1_MODEL in case['consulted_expert_ids']:
        user += ('\n\nDERIVED IMAGES: Gemini + Mask R-CNN per-original predicted boxes; not ground truth:\n'
                 + '\n'.join('Predicted-box ' + im['label'] + ' (maps to original ' + im['label'] + ')'
                             for im in case['images'] if im['role'] == 'predicted_box'))
    schema = P.read(root / 'instructions/coordinator.schema.json')[kind]
    # Preserve the cache/case labels for one-to-one mapping, and use the source
    # runner's explicit derived-image label only in the provider content parts.
    transport_images = [{**im, 'label': ('Predicted-box ' + im['label']
                        + ' (maps to original ' + im['label'] + ')')
                        if im['role'] == 'predicted_box' else im['label']} for im in case['images']]
    return B.build_request(config, (root / 'instructions/coordinator_system.txt').read_text(encoding='utf-8'),
                           user, transport_images, schema, phase)


def _phase(root, config, case, profiles, catalog, phase, enabled, sender, freeze):
    relative = Path(case['blind_id']) / (phase + '.json')
    request_path = root / 'api_requests' / relative
    attempt_path = root / 'api_attempts' / relative
    record_path = root / 'api_records' / relative
    data = {'blind_id': case['blind_id'], 'phase': phase, 'request_sha256': None,
            'request_body_sha256': None, 'raw_response': None, 'extracted_judgment': None,
            'provider_metadata': {}, 'http_status': None, 'request_id': None,
            'status': 'request_error', 'output': None, 'error_type': None, 'new_provider_attempts': 0,
            'visible_expert_ids': list(case['consulted_expert_ids'])}
    try:
        _assert_sources(freeze)
        P.verify(root, 'coordinator_materials.json')
        request = _request(root, config, case, profiles, catalog, phase, enabled)
        P.publish(request_path, {k: request[k] for k in ('url', 'body', 'metadata')})
        data['request_sha256'] = P.sha(request_path)
        data['request_body_sha256'] = hashlib.sha256(P.canonical(request['body'])).hexdigest()
        P.publish(attempt_path, {'request_sha256': data['request_sha256'],
                  'request_body_sha256': data['request_body_sha256'], 'provider': config['provider'],
                  'model': config['model'], 'blind_id': case['blind_id'], 'phase': phase,
                  'visible_expert_ids': list(case['consulted_expert_ids']), 'automatic_retries': 0})
        data['new_provider_attempts'] = 1
        data['status'] = 'model_error'
        received = (sender or B.transport)(request, config.get('timeout_seconds', 300))
        P.require(isinstance(received, dict) and isinstance(received.get('raw'), dict),
                  'Invalid sender response')
        # Check serializability before publishing a terminal record.
        P.canonical(received['raw'])
        data['raw_response'] = received['raw']
        data['http_status'] = received.get('status') if type(received.get('status')) is int else None
        data['request_id'] = B._identifier(received.get('request_id'))
        P.require(data['http_status'] is not None and 200 <= data['http_status'] < 300,
                  'Sender returned unsuccessful HTTP status')
        data['status'] = 'invalid_output'
        extracted = B.extract_response(config['provider'], received['raw'])
        data['extracted_judgment'] = extracted['judgment']
        data['provider_metadata'] = extracted['metadata']
        data['output'] = validate_decision(extracted['judgment'], case, phase)
        data['status'] = 'success'
    except Exception as exc:
        data['error_type'] = _safe_error(exc)
        if type(getattr(exc, 'status', None)) is int:
            data['http_status'] = exc.status
    data['extracted_status'] = data['status']
    P.publish(record_path, data)
    case['observed_history'].append({'kind': 'coordinator_phase', 'phase': phase,
                                    'status': data['status'], 'output': copy.deepcopy(data['output'])})
    return data


def _reveal(root, case, expert, bank, catalog, freeze):
    try:
        _assert_sources(freeze)
        P.verify(root, 'coordinator_materials.json')
        P.require(expert in budget_state(case, 'compare_1')['available_expert_ids'],
                  'Selected expert is unavailable')
        P.require(case['blind_id'] in bank and expert in bank[case['blind_id']]['experts'],
                  'Requested fixed cache is absent; no new expert call fallback')
        cached_case = bank[case['blind_id']]
        P.require(cached_case['case_identity_sha256'] == P.case_identity(case), 'Cached case identity differs')
        item = cached_case['experts'][expert]
        P.require(isinstance(item, dict) and set(item) == {'result', 'images', 'identity_sha256', 'detector_statuses'},
                  'Invalid fixed cache item')
        P.reject_labels(item)
        P.require(item['identity_sha256'] == catalog[expert]['identity_sha256'], 'Cached expert identity differs')
        P.validate_result(item['result'])
        P.require(isinstance(item['images'], list) and isinstance(item['detector_statuses'], list),
                  'Invalid cached views or detector statuses')
        originals = [im for im in case['images'] if im['role'] == 'original']
        if expert == V.TOP1_MODEL:
            labels = [im['label'] for im in originals]
            P.require(bool(item['images']) and all(isinstance(im, dict) and im.get('role') == 'predicted_box'
                      for im in item['images']) and [im['label'] for im in item['images']] == labels,
                      'TOP1 views must map one-to-one to original labels/order')
            P.require(len(item['detector_statuses']) == len(labels)
                      and all(isinstance(s, dict) and set(s) == {'original_label', 'status'}
                              and s['original_label'] == label and P.text(s['status'])
                              for s, label in zip(item['detector_statuses'], labels)),
                      'TOP1 detector status mapping differs')
            for im in item['images']:
                P.require(str(Path(im['path']).resolve()) in freeze['source_files_sha256'],
                          'Derived image was not committed before selection')
        else:
            P.require(not item['images'] and not item['detector_statuses'],
                      'Derived views/detector metadata belong to TOP1 only')
        used = case['consulted_expert_ids'] + [expert]
        images = case['images'] + copy.deepcopy(item['images'])
        P.validate_images(images, used)
        derived = P.stage_images(item['images'], root / 'derived_images' / case['blind_id'])
        case['consulted_expert_ids'].append(expert)
        case['images'].extend(derived)
        case['observed_history'].append({'kind': 'expert_result', 'expert_id': expert,
            'evidence_mode': 'fixed_cached_result', 'input_condition': V.condition(expert),
            'identity_sha256': item['identity_sha256'], 'result': copy.deepcopy(item['result']),
            'detector_statuses': copy.deepcopy(item['detector_statuses'])})
        return True
    except Exception as exc:
        case['observed_history'].append({'kind': 'expert_reveal_failure', 'expert_id': expert,
                                        'error_type': _safe_error(exc)})
        return False


def _completed(root, source_hashes, config, enabled, cases):
    seal = P.verify(root, 'coordinator_seal.json')
    P.require(seal['source_inputs_sha256'] == source_hashes and seal['cts_on'] is enabled,
              'Completed coordinator inputs or CTS intervention changed')
    P.require(seal.get('all_assigned_cases_retained') is True and seal.get('no_gold_access') is True
              and seal.get('fresh_expert_calls') == 0 and seal.get('automatic_retries') == 0,
              'Completed coordinator policy commitments differ')
    P.require(P.read(root / 'backend_config.json') == config, 'Completed coordinator configuration changed')
    freeze = P.read(root / 'freeze.json')
    _assert_sources(freeze)
    P.require(set(('proposals.json', 'backend_config.json', 'freeze.json', 'implementation.json'))
              <= set(seal['files_sha256']), 'Coordinator seal lacks required commitments')
    document = P.read(root / 'proposals.json')
    P.require(isinstance(document, dict) and set(document) == {'cases'}
              and isinstance(document['cases'], list), 'Invalid sealed proposals wrapper')
    saved = document['cases']
    P.require([c['blind_id'] for c in saved] == [c['blind_id'] for c in cases]
              == seal['case_ids'], 'Completed coordinator membership/order changed')
    for raw, case in zip(cases, saved):
        P.validate_case(case)
        P.require(P.case_identity(raw) == P.case_identity(case)
                  == seal['case_identity_sha256'][case['blind_id']], 'Completed proposal case identity differs')
    return _result(root, saved, seal['provider_attempts'], resumed=True)


def _result(root, cases, calls, resumed=False):
    successes = sum(case['proposal'] is not None for case in cases)
    return {'proposals_path': str(root / 'proposals.json'), 'dry_run': False, 'dry_run_only': False,
            'cases': len(cases), 'successful_cases': successes, 'failed_cases': len(cases) - successes,
            'provider_calls': 0 if resumed else calls, 'new_provider_attempts': 0 if resumed else calls,
            'total_provider_attempts': calls, 'fresh_expert_calls': 0, 'resumed': resumed}


def coordinate(cases, profiles, catalog, cache, run_dir, config, cts_on=True, live=False, sender=None):
    """Select/reveal/compare once and seal P-ready proposals for downstream ARM.

    The four inputs are JSON paths; ``config`` is a caller-owned dict or JSON
    path. Dry-run writes only initial selection request plans, never credentials,
    attempts, imagined expert choices, or proposals. Use a new output directory
    for a subsequent live run. Only a fully sealed live run may be resumed.
    ``sender(request, timeout)`` is an optional offline-test transport.
    """
    P.require(type(cts_on) is bool and type(live) is bool, 'CTS/live flags must be booleans')
    paths = {name: Path(value).resolve(strict=True) for name, value in
             (('cases', cases), ('profiles', profiles), ('catalog', catalog), ('cache', cache))}
    P.require(len(set(paths.values())) == 4, 'Coordinator inputs must be distinct JSON files')
    hashes = {name: P.sha(path) for name, path in paths.items()}
    cfg_path = None if isinstance(config, dict) else Path(config).resolve(strict=True)
    cfg_sha = None if cfg_path is None else P.sha(cfg_path)
    cfg = E.validate_config(config if cfg_path is None else _strict_json(cfg_path))
    profile_doc = _strict_json(paths['profiles'])
    V.validate_profiles(profile_doc)
    raw = _raw_cases(_strict_json(paths['cases']), profile_doc)
    by_expert = _catalog(_strict_json(paths['catalog']))
    bank = _cache(_strict_json(paths['cache']), raw)
    P.require(hashes == {name: P.sha(path) for name, path in paths.items()},
              'Input bytes changed during validation')
    root = Path(run_dir).resolve()
    P.require(not Path(run_dir).is_symlink(), 'Coordinator run directory must not be a symlink')
    if (root / 'coordinator_seal.json').is_file():
        return _completed(root, hashes, cfg, cts_on, raw)
    P.require(not root.exists() or (root.is_dir() and not any(root.iterdir())),
              'Incomplete/dry-run coordinator directory cannot be resumed; use a new run directory')
    root.mkdir(parents=True, exist_ok=True)
    lock = root / '.coordinator.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise ValueError('Coordinator already running or interrupted; use a new run directory') from None
    with os.fdopen(fd, 'w') as stream:
        stream.write(str(os.getpid()) + '\n')
    try:
        P.publish(root / 'backend_config.json', cfg)
        assets = {'coordinator_system.txt': P.PACKAGE / 'prompts/coordinator_system.txt',
                  'coordinator_phases.json': P.PACKAGE / 'prompts/coordinator_phases.json',
                  'coordinator.schema.json': P.PACKAGE / 'schemas/coordinator.json'}
        implementation = [P.PACKAGE / 'run.py'] + sorted((P.PACKAGE / 'cts_arm').glob('*.py')) + sorted(
            (P.PACKAGE / 'arm_api').glob('*.py'))
        P.publish(root / 'implementation.json', {'files_sha256': {
            str(path.relative_to(P.PACKAGE)): P.sha(path) for path in implementation}})
        for name, path in assets.items():
            P.publish_bytes(root / 'instructions' / name, path.read_bytes())
        for name in ('cases', 'profiles', 'catalog'):
            P.publish_bytes(root / 'inputs' / (name + '.json'), paths[name].read_bytes())
        packets = copy.deepcopy(raw)
        original_paths = [Path(im['path']) for case in raw for im in case['images']]
        for case in packets:
            case['images'] = P.stage_images(case['images'], root / 'original_images' / case['blind_id'])
        frozen_sources = list(paths.values()) + list(assets.values()) + implementation + original_paths
        if cfg_path is not None:
            frozen_sources.append(cfg_path)
        source_files = _source_files(frozen_sources, bank)
        P.require(all(source_files[str(path)] == hashes[name] for name, path in paths.items()),
                  'Input bytes changed before coordinator freeze')
        P.require(all(P.sha(root / 'inputs' / (name + '.json')) == hashes[name]
                      for name in ('cases', 'profiles', 'catalog')), 'Input snapshot differs from committed bytes')
        P.require(all(P.sha(root / 'instructions' / name) == source_files[str(path.resolve())]
                      for name, path in assets.items()), 'Prompt/schema snapshot differs from committed bytes')
        implementation_hashes = P.read(root / 'implementation.json')['files_sha256']
        P.require(all(source_files[str(path.resolve())] == implementation_hashes[str(path.relative_to(P.PACKAGE))]
                      for path in implementation), 'Implementation changed before coordinator freeze')
        P.require(all(source_files[str(Path(im['path']).resolve())] == im['sha256']
                      for case in raw for im in case['images']), 'Original pixels changed before coordinator freeze')
        if cfg_path is not None:
            P.require(source_files[str(cfg_path)] == cfg_sha, 'Configuration changed before coordinator freeze')
        freeze = {'source_inputs_sha256': hashes, 'source_input_paths': {k: str(v) for k, v in paths.items()},
                  'source_files_sha256': source_files,
                  'case_ids': [c['blind_id'] for c in raw],
                  'case_identity_sha256': {c['blind_id']: P.case_identity(c) for c in raw},
                  'cts_on': cts_on, 'live': live, 'gold_access': False,
                  'automatic_retries': 0, 'fresh_expert_calls': 0,
                  'max_coordinator_calls_per_case': 5, 'completed_seal_only_resume': True}
        P.publish(root / 'freeze.json', freeze)
        initial_files = [p for p in root.rglob('*') if p.is_file() and p != lock]
        P.publish(root / 'coordinator_materials.json', {'files_sha256': P.pinned_files(root, initial_files)})
        _assert_sources(freeze)
        if not live:
            for case in packets:
                request = _request(root, cfg, case, profile_doc, by_expert, 'select_primary', cts_on)
                P.publish(root / 'api_requests' / case['blind_id'] / 'select_primary.json',
                          {k: request[k] for k in ('url', 'body', 'metadata')})
            P.publish(root / 'dry_run.json', {'case_ids': freeze['case_ids'], 'provider_calls': 0,
                      'fresh_expert_calls': 0, 'only_phase_planned': 'select_primary',
                      'later_live_requires_new_run_directory': True})
            return {'proposals_path': None, 'dry_run': True, 'dry_run_only': True, 'cases': len(packets),
                    'provider_calls': 0, 'new_provider_attempts': 0, 'fresh_expert_calls': 0, 'resumed': False}
        calls = 0
        for case in packets:
            initial = _phase(root, cfg, case, profile_doc, by_expert, 'select_primary', cts_on, sender, freeze)
            calls += initial['new_provider_attempts']
            if initial['status'] == 'success' and _reveal(root, case,
                    initial['output']['primary_expert_id'], bank, by_expert, freeze):
                for phase in PHASES[1:]:
                    decision = _phase(root, cfg, case, profile_doc, by_expert, phase, cts_on, sender, freeze)
                    calls += decision['new_provider_attempts']
                    if decision['status'] != 'success':
                        break
                    value = decision['output']
                    if value['action'] == 'propose':
                        case['proposal'] = copy.deepcopy(value)
                        break
                    if not _reveal(root, case, value['expert_id'], bank, by_expert, freeze):
                        break
            P.validate_case(case)
        P.publish(root / 'proposals.json', {'cases': packets})
        files = [p for p in root.rglob('*') if p.is_file() and p != lock]
        P.publish(root / 'coordinator_seal.json', {'files_sha256': P.pinned_files(root, files),
                  'case_ids': freeze['case_ids'], 'case_identity_sha256': freeze['case_identity_sha256'],
                  'source_inputs_sha256': hashes, 'cts_on': cts_on, 'provider_attempts': calls,
                  'all_assigned_cases_retained': True, 'no_gold_access': True, 'fresh_expert_calls': 0,
                  'automatic_retries': 0, 'completed_seal_only_resume': True})
        return _result(root, packets, calls)
    finally:
        lock.unlink(missing_ok=True)
