"""Optional descriptive scoring, only after the entire ARM run is sealed."""
import hashlib
import json
from pathlib import Path

from . import pipeline as P


def _receipt(root, name, required):
    receipt = P.verify(root, name)
    P.require(set(required) <= set(receipt['files_sha256']),
              name + ' does not pin required artifacts')
    return receipt


def verify_completed_run(run_dir):
    """Verify all inference materials and full scope without opening labels."""
    root = Path(run_dir).resolve()
    _receipt(root, 'audit_materials.json', ('run_config.json', 'audit_manifest.json',
                                          'upstream_failures.json'))
    audit_seal = _receipt(root, 'audit_seal.json', ('audit_materials.json', 'sealed_audits.json'))
    P.require(audit_seal.get('all_audits_complete_before_cache_disclosure') is True,
              'Audit completion barrier is not sealed')
    _receipt(root, 'finalize_materials.json', ('audit_seal.json', 'finalize_manifest.json',
                                             'cache_disclosure.json'))
    final_seal = _receipt(root, 'final_seal.json', ('finalize_materials.json', 'sealed_policy_outputs.json'))
    P.require(final_seal.get('all_assigned_cases_retained') is True
              and final_seal.get('scoring_included') is False,
              'Full label-free inference scope is not sealed')
    # collect validates every job, its ordered membership, output and pinned
    # request receipts, and rejects incomplete stages before label access.
    audit_packets, audits, _ = P.collect(root, 'audit')
    final_packets, finals, _ = P.collect(root, 'finalize')
    P.require(set(audit_packets) == set(final_packets), 'ARM stage membership differs')
    P.require(P.read(root / 'sealed_audits.json') ==
              {'cases': [audits[k] for k in sorted(audits)]},
              'Sealed audits differ from verified stage outputs')
    failures = P.read(root / 'upstream_failures.json')
    P.require(isinstance(failures, dict) and set(failures) == {'cases'}
              and isinstance(failures['cases'], list), 'Invalid upstream failure wrapper')
    failure_ids = set()
    for row in failures['cases']:
        P.require(isinstance(row, dict) and set(row) == {'blind_id', 'status', 'selected_option'}
                  and row['status'] == 'upstream_failure' and row['selected_option'] is None,
                  'Invalid upstream failure')
        bid = row['blind_id']
        P.require(isinstance(bid, str) and bid not in failure_ids and bid not in audit_packets,
                  'Duplicate or overlapping upstream failure')
        failure_ids.add(bid)
    expected = [{'blind_id': bid, 'status': 'success', **finals[bid]} for bid in sorted(finals)]
    expected += failures['cases']
    expected.sort(key=lambda row: row['blind_id'])
    policy = P.read(root / 'sealed_policy_outputs.json')
    P.require(policy == {'cases': expected, 'gold_access': False},
              'Sealed policy outputs differ from verified stage outputs')
    scope = P.read(root / 'run_config.json')['scope']
    P.require(type(scope) is int and scope > 0 and len(expected) == scope,
              'Full assigned scope is not complete')
    return {'root': root, 'outputs': expected, 'packets': audit_packets}


def _counts(rows):
    n = len(rows)
    return {'cases': n, 'correct': sum(r['correct'] for r in rows),
            'wrong': sum(not r['correct'] for r in rows),
            'accuracy': sum(r['correct'] for r in rows) / n if n else None,
            'proposal_correct': sum(r['proposal_correct'] for r in rows),
            'proposal_accuracy': sum(r['proposal_correct'] for r in rows) / n if n else None,
            'proposals_corrected': sum(not r['proposal_correct'] and r['correct'] for r in rows),
            'proposals_harmed': sum(r['proposal_correct'] and not r['correct'] for r in rows),
            'missing_proposals': sum(r['proposal_option'] is None for r in rows),
            'failed_final_outputs': sum(r['selected_option'] is None for r in rows)}


def score(run_dir, labels, output):
    """Write a new local score file; labels never enter the inference run.

    labels must be exactly {"cases": [{"blind_id": ..., "reference_option":
    "A"|"B"|"C"|"D"}, ...]} with the same complete case membership. Null or
    failed predictions count as incorrect in the assigned denominator.
    """
    verified = verify_completed_run(run_dir)
    root = verified['root']
    label_path, output_path = Path(labels).resolve(), Path(output).resolve()
    P.require(not label_path.is_relative_to(root), 'Keep labels outside the inference run directory')
    P.require(not output_path.is_relative_to(root), 'Write scores outside the inference run directory')
    P.require(not output_path.exists(), 'Score output already exists')
    # This is deliberately the first label access, after all four seals and
    # sealed_policy_outputs.json have been verified above.
    label_bytes = label_path.read_bytes()
    label_doc = json.loads(label_bytes)
    P.require(isinstance(label_doc, dict) and set(label_doc) == {'cases'}
              and isinstance(label_doc['cases'], list), 'Invalid label document')
    by_id = {}
    for row in label_doc['cases']:
        P.require(isinstance(row, dict) and set(row) == {'blind_id', 'reference_option'}
                  and isinstance(row['blind_id'], str) and row['reference_option'] in tuple('ABCD'),
                  'Labels require blind_id/reference_option only')
        P.require(row['blind_id'] not in by_id, 'Duplicate label ID')
        by_id[row['blind_id']] = row['reference_option']
    P.require(set(by_id) == {row['blind_id'] for row in verified['outputs']},
              'Labels must match the entire sealed scope exactly')
    rows, groups = [], {}
    for final in verified['outputs']:
        bid = final['blind_id']
        packet = verified['packets'].get(bid)
        proposal = packet['proposal']['selected_option'] if packet else None
        selected = final['selected_option']
        row = {'blind_id': bid, 'proposal_option': proposal, 'selected_option': selected,
               'reference_option': by_id[bid], 'proposal_correct': proposal == by_id[bid],
               'correct': selected == by_id[bid], 'status': final['status'],
               'q_type': packet['q_type'] if packet else None,
               'visual_condition': packet['visual_condition'] if packet else None}
        rows.append(row)
        groups.setdefault((row['q_type'], row['visual_condition']), []).append(row)
    result = {'scope': len(rows), **_counts(rows),
              'by_task_condition': [{'q_type': task, 'visual_condition': visual, **_counts(group)}
                                    for (task, visual), group in sorted(
                                        groups.items(), key=lambda item: (item[0][0] or '', item[0][1] or ''))],
              'cases': rows, 'labels_sha256': hashlib.sha256(label_bytes).hexdigest(),
              'final_seal_sha256': P.sha(root / 'final_seal.json'),
              'sealed_policy_outputs_sha256': P.sha(root / 'sealed_policy_outputs.json'),
              'failed_or_null_predictions_count_as_wrong': True}
    # Exclusive creation also protects against a concurrent writer; publishing
    # identical scores again still requires a fresh output path.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('xb') as stream:
        stream.write(P.canonical(result))
    return {'output': str(output_path), 'scope': len(rows),
            'correct': result['correct'], 'accuracy': result['accuracy'], 'provider_calls': 0}
