#!/usr/bin/env python3
"""Coordinator, CTS and ARM with caller-selected Gemini or GPT; dry-run by default."""
import argparse
import hashlib
import json
from pathlib import Path

from cts_arm import pipeline as P
from cts_arm import validation_profiles as V


def backend_configuration(args):
    """Choose a provider without selecting a model or inference parameters."""
    from arm_api.execution import validate_config, PARAMETER_FIELDS
    if args.backend_config is not None:
        P.require(not any(value is not None for value in [args.backend, args.model, args.parameters,
                      args.api_key_env, args.base_url]),
                  'Use either --backend-config or --backend/--model, not both')
        return validate_config(P.read(args.backend_config))
    P.require(args.backend is not None and args.model is not None,
              'Supply --backend gpt|gemini and --model, or your own --backend-config')
    parameters = P.read(args.parameters) if args.parameters is not None else {}
    P.require(isinstance(parameters, dict) and set(parameters) <= PARAMETER_FIELDS,
              'Parameter file may contain optional inference/timeout fields only; choose provider/model/auth separately')
    provider = 'openai' if args.backend == 'gpt' else 'gemini'
    config = {'provider': provider, 'model': args.model,
              'api_key_env': args.api_key_env or ('OPENAI_API_KEY' if provider == 'openai' else 'GEMINI_API_KEY'),
              **parameters}
    if args.base_url is not None:
        config['base_url'] = args.base_url
    return validate_config(config)


def add_backend_arguments(parser):
    parser.add_argument('--backend', choices=['gpt', 'gemini'], help='Choose the provider')
    parser.add_argument('--model', help='Your model/deployment ID; no model is selected by this package')
    parser.add_argument('--parameters', type=Path, help='Optional caller-owned JSON inference parameters; no presets are bundled')
    parser.add_argument('--api-key-env', help='Name of your credential environment variable, never its value')
    parser.add_argument('--base-url', help='Optional provider-compatible HTTPS base URL')
    parser.add_argument('--backend-config', type=Path, help='Alternative: your own complete backend configuration file')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('build-cts')
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--report-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--expected-cases', type=int, required=True)
    p.add_argument('--expected-nobox', type=int, required=True)
    for command in ('coordinate', 'run-all'):
        p = sub.add_parser(command)
        for name in ('cases', 'profiles', 'catalog', 'cache', 'run-dir'):
            p.add_argument('--' + name, type=Path, required=True)
        add_backend_arguments(p)
        p.add_argument('--cts', choices=['on', 'off'], default='on')
        p.add_argument('--live', action='store_true', help='Authorize provider requests; default only writes coordinator request plans')
    p = sub.add_parser('prepare-audits')
    for name in ['cases', 'profiles', 'run-dir', 'cache-sha256', 'catalog']:
        p.add_argument('--' + name, required=True)
    add_backend_arguments(p)
    p.add_argument('--cts', choices=['on', 'off'], default='on')
    p = sub.add_parser('infer')
    p.add_argument('--run-dir', required=True)
    p.add_argument('--stage', choices=['audit', 'finalize'], required=True)
    p.add_argument('--live', action='store_true', help='Send paid provider requests; default only writes request plans')
    for name in ['seal-audits', 'prepare-finals', 'seal-finals']:
        p = sub.add_parser(name)
        p.add_argument('--run-dir', required=True)
        if name == 'prepare-finals':
            p.add_argument('--cache', required=True)
    p = sub.add_parser('score', help='Score a fully sealed ARM run using separately supplied labels')
    p.add_argument('--run-dir', type=Path, required=True, help='The ARM run directory (run-all creates RUN_DIR/arm)')
    p.add_argument('--labels', type=Path, required=True, help='External JSON: {"cases":[{"blind_id":...,"reference_option":...}]}')
    p.add_argument('--output', type=Path, required=True, help='A new local output path outside the run directory')
    args = parser.parse_args(argv)
    if args.command == 'build-cts':
        raw = args.report.read_bytes()
        P.require(hashlib.sha256(raw).hexdigest() == args.report_sha256, 'Report SHA differs')
        value = V.build_profiles(json.loads(raw), report_sha256=args.report_sha256,
            expected_selection_cases=args.expected_cases, expected_nobox_cases=args.expected_nobox)
        P.publish(args.output, value)
        result = {'output': str(args.output), 'provider_calls': 0}
    elif args.command in {'coordinate', 'run-all'}:
        if args.command == 'coordinate':
            from cts_arm.coordinator import coordinate as execute
        else:
            from cts_arm.workflow import run_all as execute
        result = execute(args.cases, args.profiles, args.catalog, args.cache, args.run_dir,
                         backend_configuration(args), args.cts == 'on', args.live)
    elif args.command == 'prepare-audits':
        from arm_api.execution import prepare
        config = backend_configuration(args)
        result = prepare(args.cases, args.profiles, args.catalog, args.run_dir,
                         args.cache_sha256, config, args.cts == 'on')
    elif args.command == 'infer':
        from arm_api.execution import infer_stage
        result = infer_stage(args.run_dir, args.stage, args.live)
    elif args.command == 'seal-audits':
        result = P.seal_audits(args.run_dir)
    elif args.command == 'prepare-finals':
        result = P.prepare_finals(args.run_dir, args.cache)
    elif args.command == 'score':
        from cts_arm.scoring import score
        result = score(args.run_dir, args.labels, args.output)
    else:
        result = P.seal_finals(args.run_dir)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
