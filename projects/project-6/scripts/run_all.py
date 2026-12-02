"""Run the complete ontology mapping pipeline from the project source inputs.

Usage: python scripts/run_all.py [--resume]
Run in the project's configured Python environment. Existing validated
checkpoints are reused by the individual scripts; no intermediates are required.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Stage 3 recovery is part of Stage 3, not a separate numbered pipeline stage.
# (stage, script, resume supported, success report, expected status)
STAGES = [
    ('1', 'ingest_csv.py', False, 'ingestion_report.json', 'passed'),
    ('2', 'inventory_ontology.py', False, 'ontology_inventory_report.json', 'passed'),
    ('3', 'propose_mappings_llm.py', True, 'mapping_proposals_report.json', 'passed_provisional'),
    ('3 recovery', 'recover_stage3_gaps.py', True, 'mapping_proposals_report.json', 'passed_provisional'),
    ('4', 'generate_candidate_axioms.py', False, 'candidate_axioms_report.json', 'passed'),
    ('5', 'split_train_valid.py', False, 'train_valid_report.json', 'passed'),
    ('6', 'train_mowl.py', True, 'stage6_report.json', 'passed_pending_stage7'),
    ('7', 'filter_candidates_hybrid.py', False, 'hybrid_filter_report.json', 'passed_pending_stage8_reasoning'),
    ('8', 'merge_and_reason.py', False, 'merge_reason_report.json', 'passed'),
    ('9', 'generate_knowledge_graph.py', False, 'knowledge_graph_report.json', 'passed_pending_stage10'),
    ('10', 'generate_qc_llm.py', True, 'qc_generation_report.json', 'passed_pending_stage11'),
    ('11', 'validate_outputs.py', False, 'final_validation_report.json', 'passed'),
]
MAX_ATTEMPTS = 3  # Initial execution plus at most two retries for resumable stages.
RETRY_DELAY = 10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true',
                        help='Continue from the first unsuccessful script in the previous execution report')
    args = parser.parse_args()
    started = time.perf_counter()
    reports = ROOT / 'reports'
    reports.mkdir(exist_ok=True)
    report_path = reports / 'pipeline_execution_report.json'
    report = {'status': 'running', 'stages': [], 'published': False}
    start_index = 0
    previous_elapsed = 0.0
    if args.resume:
        # Refuse to guess which scripts completed if the report is missing or invalid.
        try:
            previous = json.loads(report_path.read_text(encoding='utf-8'))
            if previous.get('status') not in ('running', 'failed', 'interrupted'):
                raise ValueError('Previous report is not an unfinished pipeline run')
            old_steps = previous['stages']
            if not isinstance(old_steps, list) or len(old_steps) > len(STAGES):
                raise ValueError('Unexpected stage history')
            for step, (stage, script, _, filename, expected) in zip(old_steps, STAGES):
                if (step.get('stage'), step.get('script'), step.get('report')) != (stage, script, f'reports/{filename}'):
                    raise ValueError('Previous execution report does not match the current stage sequence')
                if step.get('status') != 'passed':
                    break
                result = json.loads((reports / filename).read_text(encoding='utf-8'))
                if step.get('stage_report_status') != expected or result.get('status') != expected:
                    raise ValueError(f'Stage {stage} no longer has its expected success status')
                if stage == '8' and result.get('publication_written') is not True:
                    raise ValueError('Stage 8 publication is not verified')
                report['stages'].append(step)
                start_index += 1
            previous_elapsed = float(previous.get('elapsed_seconds', 0))
            # Keep the original failed/interrupted report for audit purposes.
            backup = reports / 'pipeline_execution_report.previous.json'
            backup.write_text(json.dumps(previous, indent=2) + '\n', encoding='utf-8')
            report['resumed_from_stage'] = STAGES[start_index][0] if start_index < len(STAGES) else None
            report['previous_elapsed_seconds'] = previous_elapsed
            print(f'Resuming: {start_index}/{len(STAGES)} scripts previously passed.', flush=True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f'Cannot resume: {exc}. Existing execution report left unchanged.', file=sys.stderr)
            return 1

    def save():
        report['elapsed_seconds'] = round(previous_elapsed + time.perf_counter() - started, 3)
        tmp = report_path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        tmp.replace(report_path)

    save()
    try:
        missing = [script for _, script, _, _, _ in STAGES
                   if not (ROOT / 'scripts' / script).is_file()]
        if missing:
            raise RuntimeError('Missing scripts: ' + ', '.join(missing))

        env = os.environ.copy()
        env.setdefault('LLM_TIMEOUT_SECONDS', '900')
        env.setdefault('LLM_STAGE3_SIMPLE_REASONING_EFFORT', 'medium')
        # One request attempt inside the API helper; the runner owns retries.
        env['LLM_MAX_ATTEMPTS'] = '1'
        for i, (stage, script, resume, filename, expected) in enumerate(STAGES[start_index:], start_index + 1):
            print(f'\n[{i}/{len(STAGES)}] Stage {stage}: {script}', flush=True)
            step_started = time.perf_counter()
            step = {'stage': stage, 'script': script, 'status': 'running',
                    'attempts': [], 'report': f'reports/{filename}'}
            report['stages'].append(step)
            save()
            cmd = [sys.executable, '-u', str(ROOT / 'scripts' / script)]
            if resume:
                cmd.append('--resume')
            limit = MAX_ATTEMPTS if resume else 1
            for attempt in range(1, limit + 1):
                print(f'  Attempt {attempt}/{limit}', flush=True)
                attempt_started = time.perf_counter()
                code = subprocess.run(cmd, cwd=ROOT, env=env).returncode
                step['attempts'].append({'attempt': attempt, 'exit_code': code,
                                         'elapsed_seconds': round(time.perf_counter() - attempt_started, 3)})
                save()
                if code == 0:
                    break
                if code in (130, -2, -1073741510, 3221225786):
                    raise KeyboardInterrupt
                if attempt == limit:
                    raise RuntimeError(f'Stage {stage} failed (exit code {code})')
                print('  Retrying with --resume; completed checkpoints will be reused when they match.', flush=True)
                time.sleep(RETRY_DELAY)

            # The recovery script may legitimately do nothing; it still verifies
            # its inputs, and the Stage 3 mapping report must remain successful.
            result = json.loads((reports / filename).read_text(encoding='utf-8'))
            if result.get('status') != expected:
                raise RuntimeError(f'Stage {stage}: expected {expected}, got {result.get("status")}')
            if stage == '8' and result.get('publication_written') is not True:
                raise RuntimeError('Stage 8 did not publish the expanded ontology')
            if stage == '11' and (result.get('published') is not True or
                                  result.get('shacl_status') != 'passed' or
                                  result.get('hermit_status') != 'passed'):
                raise RuntimeError('Stage 11 did not validate and publish the knowledge graph')
            step.update(status='passed', stage_report_status=expected,
                        elapsed_seconds=round(time.perf_counter() - step_started, 3))
            save()
            print(f'  Stage {stage} PASSED', flush=True)

        final = json.loads((reports / 'final_validation_report.json').read_text(encoding='utf-8'))
        if (final.get('status') != 'passed' or final.get('published') is not True or
                final.get('shacl_status') != 'passed' or final.get('hermit_status') != 'passed'):
            raise RuntimeError('Final validation/publication not verified')
        outputs = ['output/neomodule.ttl', 'output/kgout.ttl']
        if not all((ROOT / name).is_file() and (ROOT / name).stat().st_size for name in outputs):
            raise RuntimeError('One or both final outputs are missing or empty')
        report.update(status='passed', published=True, outputs=outputs)
        save()
        print('\nPIPELINE PASSED: all 12 scripts completed (including previously passed stages).', flush=True)
        for name in outputs:
            print(f'  {name}', flush=True)
        print(f'  {report_path.relative_to(ROOT)}', flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        interrupted = isinstance(exc, KeyboardInterrupt)
        message = 'Interrupted by user' if interrupted else str(exc)
        status = 'interrupted' if interrupted else 'failed'
        if report['stages'] and report['stages'][-1]['status'] == 'running':
            report['stages'][-1].update(status=status, error=message)
        report.update(status=status, error=message, published=False)
        save()
        print(f'\nPIPELINE {status.upper()}: {message}', file=sys.stderr, flush=True)
        print('No later stages were started. Checkpoints have not been deleted.', file=sys.stderr, flush=True)
        return 130 if interrupted else 1


if __name__ == '__main__':
    sys.exit(main())
