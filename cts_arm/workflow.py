"""Label-free coordinator → CTS/ARM orchestration, with explicit live execution."""
from pathlib import Path

from arm_api import execution as E
from . import pipeline as P


def _verified(root, receipt, required=()):
    value = P.verify(root, receipt)
    P.require(set(required) <= set(value['files_sha256']),
              receipt + ' does not pin required artifacts')
    return value


def _arm_inputs(root, proposals, profiles, catalog, cache_sha256, config, cts_on):
    _verified(root, 'audit_materials.json', ('run_config.json', 'backend_config.json',
                                          'implementation.json', 'audit_manifest.json',
                                          'upstream_failures.json'))
    settings = P.read(root / 'run_config.json')
    P.require(settings['source_cases_sha256'] == P.sha(proposals)
              and settings['source_profiles_sha256'] == P.sha(profiles)
              and settings['source_catalog_sha256'] == P.sha(catalog)
              and settings['cache_sha256'] == cache_sha256
              and settings['cts'] == ('on' if cts_on else 'off'),
              'ARM run inputs differ from this workflow')
    P.require(P.read(root / 'backend_config.json') == config,
              'ARM backend differs from this workflow')


def run_all(cases, profiles, catalog, cache, run_dir, config, cts_on=True, live=False, sender=None):
    """Run the complete label-free process; remote calls require live=True.

    A dry run plans only the first coordinator phase because subsequent phases
    depend on real judgments. Use a new directory to begin a live run after a
    coordinator dry run. Completed seals are verified and reused; interrupted
    ARM attempts follow execution.infer_stage's conservative resume behavior.
    """
    from .coordinator import coordinate

    root = Path(run_dir).resolve()
    if (root / 'workflow_completion.json').exists():
        _verified(root, 'workflow_completion.json',
                  ('workflow_inputs.json', 'coordinator/coordinator_seal.json',
                   'arm/audit_materials.json', 'arm/audit_seal.json',
                   'arm/finalize_materials.json', 'arm/final_seal.json',
                   'arm/sealed_policy_outputs.json'))
    config = E.validate_config(config if isinstance(config, dict) else P.read(config))
    sources = {name: P.sha(path) for name, path in
               [('cases', cases), ('profiles', profiles), ('catalog', catalog), ('cache', cache)]}
    P.publish(root / 'workflow_inputs.json', {'source_inputs_sha256': sources,
              'backend': config, 'cts_on': cts_on, 'gold_access': False})
    coordinated = coordinate(cases, profiles, catalog, cache, root / 'coordinator',
                             config, cts_on=cts_on, live=live, sender=sender)
    if coordinated.get('dry_run'):
        P.require(not live, 'Live coordinator returned an incomplete dry run')
        return {'dry_run': True, 'dry_run_only': True, 'complete': False, 'run_dir': str(root),
                'coordinator': coordinated, 'arm_started': False, 'provider_calls': 0}

    coordinator_root = root / 'coordinator'
    coordinator_seal = _verified(coordinator_root, 'coordinator_seal.json',
                                ('proposals.json', 'backend_config.json',
                                 'implementation.json', 'freeze.json'))
    P.require(coordinator_seal.get('all_assigned_cases_retained') is True,
              'Coordinator scope is not sealed')
    P.require(coordinator_seal.get('source_inputs_sha256') == sources
              and coordinator_seal.get('cts_on') == cts_on
              and coordinator_seal.get('no_gold_access') is True,
              'Coordinator seal differs from this label-free workflow')
    P.require(P.read(coordinator_root / 'backend_config.json') == config,
              'Coordinator backend differs from this workflow')
    proposals = coordinator_root / 'proposals.json'
    P.require(Path(coordinated['proposals_path']).resolve() == proposals,
              'Coordinator returned a proposal path outside its seal')
    # A non-live invocation must never advance ARM, even when coordinator
    # artifacts already exist from an earlier live invocation.
    if not live:
        return {'dry_run': True, 'dry_run_only': True, 'complete': False, 'run_dir': str(root),
                'coordinator': coordinated, 'arm_started': False, 'provider_calls': 0}

    arm = root / 'arm'
    if not (arm / 'audit_materials.json').exists():
        E.prepare(proposals, profiles, catalog, arm, sources['cache'], config, cts_on)
    _arm_inputs(arm, proposals, profiles, catalog, sources['cache'], config, cts_on)

    stages = {}
    if (arm / 'audit_seal.json').exists():
        _verified(arm, 'audit_seal.json', ('audit_materials.json', 'sealed_audits.json'))
        stages['audit'] = {'resumed_seal': True, 'new_provider_attempts': 0}
    else:
        stages['audit'] = E.infer_stage(arm, 'audit', live=True, sender=sender)
        P.seal_audits(arm)
    if (arm / 'finalize_materials.json').exists():
        _verified(arm, 'finalize_materials.json', ('audit_seal.json', 'finalize_manifest.json',
                                                'cache_disclosure.json'))
    else:
        P.prepare_finals(arm, cache)
    if (arm / 'final_seal.json').exists():
        _verified(arm, 'final_seal.json', ('finalize_materials.json', 'sealed_policy_outputs.json'))
        stages['finalize'] = {'resumed_seal': True, 'new_provider_attempts': 0}
    else:
        stages['finalize'] = E.infer_stage(arm, 'finalize', live=True, sender=sender)
        P.seal_finals(arm)

    # Full chain validation also checks full-scope membership, failure rows and
    # the actual proposal baseline, without reading or accepting any labels.
    from .scoring import verify_completed_run
    verified = verify_completed_run(arm)
    paths = [root / 'workflow_inputs.json', coordinator_root / 'coordinator_seal.json']
    paths += [arm / name for name in ('audit_materials.json', 'audit_seal.json',
                                     'finalize_materials.json', 'final_seal.json',
                                     'sealed_policy_outputs.json')]
    P.publish(root / 'workflow_completion.json', {
        'files_sha256': P.pinned_files(root, paths), 'complete': True,
        'scope': len(verified['outputs']), 'gold_access': False, 'scoring_included': False})
    _verified(root, 'workflow_completion.json')
    attempts = coordinated.get('new_provider_attempts', 0) + sum(
        stage.get('new_provider_attempts', 0) for stage in stages.values())
    return {'dry_run': False, 'dry_run_only': False, 'complete': True, 'run_dir': str(root),
            'arm_run_dir': str(arm), 'scope': len(verified['outputs']),
            'new_provider_attempts': attempts, 'coordinator': coordinated, 'stages': stages,
            'completion': str(root / 'workflow_completion.json')}
