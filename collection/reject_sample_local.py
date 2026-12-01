"""Local rejection sampling against a pod-served 31B.

Runs N autonomous graded episodes of a task via the swegemma CLI (eval_episode_local.py):
generation happens on the pod (MODEL_PROXY_URL, over the SSH tunnel), grading happens here in
Docker (swebench-sandbox:latest) against local snapshots + graph assets. Resolved trajectories
are copied to kept_traces/ AS THEY COMPLETE, so a Ctrl-C keeps every success so far.

Usage:
  ./bin/python pod_collect_v1/reject_sample_local.py --task rich_2725 --samples 20 --concurrency 8
Env (defaults shown) can override MODEL_PROXY_URL / MODEL_PROXY_API_KEY.
"""
import argparse, asyncio, json, os, re, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = PROJECT / 'pod_collect_data'
SUBMISSION = ROOT / 'submission'
# newline-fixed tasks (trailing \n on patch/test_patch); required for fastapi new-file
# test_patches to apply under git apply. Falls back to the raw file if the fix is absent.
TASKS_JSONL = (PROJECT / 'pod_collect_data' / 'tasks_nlfix.jsonl'
               if (PROJECT / 'pod_collect_data' / 'tasks_nlfix.jsonl').is_file()
               else PROJECT / 'requests_tasks_download' / 'tasks.jsonl')
EPISODE = ROOT / 'eval_episode_local.py'
PY = PROJECT / 'bin' / 'python'

RESOLVED_RE = re.compile(r'Evaluation complete:\s*(\d+)\s*/\s*(\d+)\s*resolved')


def read_result(out: Path, task: str, stdout: str):
    """Return (resolved: bool, tool_calls: int|None) from the authoritative task_results.jsonl,
    falling back to the CLI stdout line."""
    tr = out / 'task_results.jsonl'
    if tr.is_file():
        for line in tr.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if row.get('instance_id') == task:
                return bool(row.get('resolved')), row.get('tool_calls')
    m = RESOLVED_RE.search(stdout)
    return (bool(m and int(m.group(1)) > 0), None)


def find_trace(out: Path, task: str):
    direct = out / 'traces' / f'trace_{task}.json'
    if direct.is_file():
        return direct
    for j in out.rglob('*.json'):
        try:
            if '"steps"' in j.read_text(errors='ignore'):
                return j
        except Exception:
            continue
    return None


async def run_sample(task: str, idx: int, out_root: Path, kept: Path, env: dict, budget: dict, sem):
    async with sem:
        out = out_root / task / f's{idx:03d}'
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        cmd = [str(PY), str(EPISODE), 'eval',
               '--tasks', str(TASKS_JSONL), '--snapshots-dir', str(DATA / 'snapshots'),
               '--submission-dir', str(SUBMISSION), '--task-id', task,
               '--results-dir', str(out), '--sandbox', 'docker',
               '--image', 'swebench-sandbox:latest',
               '--max-time-minutes', str(budget['minutes']), '--max-tool-calls', str(budget['tools']),
               '--max-turns', str(budget['turns']), '--timeout-seconds', str(budget['timeout']),
               '--concurrency', '1', '--display', 'single']
        t0 = time.time()
        proc = await asyncio.create_subprocess_exec(
            *cmd, cwd=str(PROJECT), env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        raw, _ = await proc.communicate()
        dur = round(time.time() - t0, 1)
        txt = raw.decode('utf-8', 'replace')
        (out / 'console.log').write_text(txt)
        resolved, tool_calls = read_result(out, task, txt)
        rec = {'task': task, 'sample': idx, 'resolved': resolved, 'tool_calls': tool_calls,
               'returncode': proc.returncode, 'duration_s': dur}
        if resolved:
            tr = find_trace(out, task)
            if tr:
                dest = kept / f'{task}__s{idx:03d}.json'
                shutil.copyfile(tr, dest)
                rec['kept_trace'] = str(dest)
        with (out_root / '_progress.jsonl').open('a') as fh:
            fh.write(json.dumps(rec) + '\n')
        print(f'[{task} s{idx:03d}] resolved={resolved} tools={tool_calls} '
              f'rc={proc.returncode} {dur}s'
              + ('  -> kept' if rec.get('kept_trace') else ''), flush=True)
        return rec


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', help='single task id')
    ap.add_argument('--tasks', help='comma-separated task ids (overrides --task)')
    ap.add_argument('--name', default=None, help='run folder name (default derived)')
    ap.add_argument('--samples', type=int, default=20)
    ap.add_argument('--concurrency', type=int, default=8)
    ap.add_argument('--out', type=Path, default=PROJECT / 'data_btata' / 'pod_collect_runs')
    ap.add_argument('--minutes', type=float, default=6.5)
    ap.add_argument('--tools', type=int, default=90)
    ap.add_argument('--turns', type=int, default=100)
    ap.add_argument('--timeout', type=int, default=120)
    a = ap.parse_args()

    tasks = ([t.strip() for t in a.tasks.split(',') if t.strip()] if a.tasks
             else [a.task] if a.task else None)
    if not tasks:
        raise SystemExit('give --task <id> or --tasks a,b,c')
    run_name = a.name or (f'{tasks[0]}_x{a.samples}' if len(tasks) == 1
                          else f'{len(tasks)}tasks_x{a.samples}')
    out_root = a.out / run_name
    kept = out_root / 'kept_traces'
    kept.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ,
               MODEL_PROXY_URL=os.environ.get('MODEL_PROXY_URL', 'http://127.0.0.1:8000/v1'),
               MODEL_PROXY_API_KEY=os.environ.get('MODEL_PROXY_API_KEY', 'EMPTY'),
               KAGGLE_SANDBOX_DIR=str(DATA / 'sandbox'),
               LITELLM_LOCAL_MODEL_COST_MAP='True',
               AGL_SUBMISSION_DIR=str(SUBMISSION))
    budget = {'minutes': a.minutes, 'tools': a.tools, 'turns': a.turns, 'timeout': a.timeout}

    # preflight: pod reachable
    import urllib.request
    req = urllib.request.Request(env['MODEL_PROXY_URL'] + '/models',
                                 headers={'Authorization': 'Bearer ' + env['MODEL_PROXY_API_KEY']})
    ids = [m['id'] for m in json.loads(urllib.request.urlopen(req, timeout=8).read())['data']]
    if 'gemma-4-31b-it-qat-w4a16-ct' not in ids:
        raise SystemExit(f'pod not serving the 31B (got {ids}); is the tunnel up?')
    print(f'pod OK ({ids}); {len(tasks)} task(s) x{a.samples} = {len(tasks)*a.samples} episodes, '
          f'concurrency {a.concurrency} -> {out_root}', flush=True)

    sem = asyncio.Semaphore(a.concurrency)
    # task-ordered submission: earlier tasks finish first if the run is interrupted
    jobs = [run_sample(task, i, out_root, kept, env, budget, sem)
            for task in tasks for i in range(a.samples)]
    results = await asyncio.gather(*jobs)

    by_task = {}
    for r in results:
        d = by_task.setdefault(r['task'], {'samples': 0, 'resolved': 0})
        d['samples'] += 1
        d['resolved'] += int(bool(r['resolved']))
    durs = [r['duration_s'] for r in results]
    total_res = sum(1 for r in results if r['resolved'])
    summary = {'tasks': tasks, 'samples_per_task': a.samples,
               'total_episodes': len(results), 'total_resolved': total_res,
               'kept_traces': len(list(kept.glob('*.json'))),
               'mean_duration_s': round(sum(durs) / len(durs), 1), 'max_duration_s': max(durs),
               'by_task': by_task, 'results': results}
    (out_root / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('\n=== COLLECTION SUMMARY ===', flush=True)
    for t in tasks:
        d = by_task.get(t, {'resolved': 0, 'samples': 0})
        print(f'  {t:<14s} {d["resolved"]:2d}/{d["samples"]:2d} resolved', flush=True)
    print(f'TOTAL {total_res}/{len(results)} resolved; kept {summary["kept_traces"]} traces; '
          f'mean {summary["mean_duration_s"]}s, max {summary["max_duration_s"]}s', flush=True)
    print(f'-> {out_root}/summary.json  |  kept_traces/', flush=True)


if __name__ == '__main__':
    asyncio.run(main())
