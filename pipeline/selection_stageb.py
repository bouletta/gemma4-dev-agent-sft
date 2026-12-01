"""Stage B selection: (b) targeted source-reveal review -> (c) strategy-aware dedup -> cap 8.
NOTHING is deleted; this only chooses the strict pilot set and records clusters + reserve.
Reads audit_manifest_v2.jsonl (verdicts) + render_manifest.jsonl (token counts) + traces.
Writes stageb_selection.json and prints the acceptance-relevant distributions.

Source review (b): a flagged run_command reveal is a FALSE POSITIVE if its stdout returned
no source (empty/whitespace/error) or only filenames. A trace is RECLAIMABLE iff it has NO
genuine source-returning reveal. Confirmed-FP traces rejoin the pool; genuine source-dependent
stay out of the strict pilot. Anchor matching is NOT used as proof of independence.

Dedup (c): within (task + base snapshot), cluster by a COMBINED signature -- production-edit
set AND ordered graph-retrieval trajectory -- never patch alone or tool-name sequence alone.
Representative = tightest grounded+verified path; a distinct recovery example is kept too.
Everything else -> reserve.
"""
import json, re, hashlib
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parent
V2 = {json.loads(l)['trace']: json.loads(l) for l in (ROOT / 'audit_manifest_v2.jsonl').open()}
RM = {json.loads(l)['trace']: json.loads(l) for l in (ROOT / 'render_manifest.jsonl').open()}


def obs_stdout(step):
    o = step.get('observation')
    c = o.get('content') if isinstance(o, dict) else o
    if not isinstance(c, str):
        return None, 'none'
    try:
        d = json.loads(c)
        st = d.get('status')
        return (d.get('stdout') if isinstance(d, dict) else None), st
    except Exception:
        return c, 'unknown'


def review_source_reveal(trace_name):
    """Return (reclaimable, detail). Reclaimable iff no flagged reveal returned real source."""
    d = json.loads((ROOT / 'kept_traces' / trace_name).read_text())
    steps = {s.get('step_id'): s for s in d['steps'] if s.get('source') == 'agent'}
    genuine, fp = [], []
    for rev in V2[trace_name]['source_reveal']:
        s = steps.get(rev['step_id'])
        if not s:
            continue
        stdout, status = obs_stdout(s)
        text = (stdout or '').strip()
        # filename-only? (lines without ':' separating path:content, or pure paths)
        lines = [ln for ln in text.splitlines() if ln.strip()]
        filename_only = bool(lines) and all(re.fullmatch(r'[\w./\-]+', ln.strip()) for ln in lines[:20])
        if status not in ('ok', 'unknown', None) or not text or filename_only:
            fp.append({**rev, 'why': 'no_source' if not text else ('status_' + str(status)) if status not in ('ok', None, 'unknown') else 'filenames_only'})
        else:
            genuine.append({**rev, 'stdout_len': len(text)})
    return (len(genuine) == 0), {'genuine': genuine, 'fp': fp}


# scaffolding (reproducer/test) files do not define the repair; excluded from the patch sig
SCAFFOLD = re.compile(r'(^$|repro|reproduce|bug|fix|scratch|tmp|test_|_test|check|snippet)', re.I)


def _toks(s):
    return set(re.findall(r'\w+', s))


# ---- patch + retrieval signatures for dedup ----
def signatures(trace_name):
    d = json.loads((ROOT / 'kept_traces' / trace_name).read_text())
    repair_files = set()
    source_bodies = []   # normalized bodies of REPO-SOURCE edits only
    retrieval = []
    repro = test_run = False
    recovery = 0
    for s in d['steps']:
        if s.get('source') != 'agent':
            continue
        for tc in (s.get('tool_calls') or []):
            fn = tc.get('function_name') or tc.get('name') or ''
            a = tc.get('arguments') if isinstance(tc.get('arguments'), dict) else {}
            if fn in ('edit_file', 'write_file'):
                fp = a.get('filepath') or a.get('filePath') or ''
                body = a.get('new_string') or a.get('content') or ''
                base = fp.split('/')[-1]
                if not SCAFFOLD.search(base):          # repo-source edit = the actual repair
                    repair_files.add(fp)
                    source_bodies.append(re.sub(r'\s+', ' ', body).strip())
            elif fn == 'search_similar_code':
                retrieval.append((a.get('query') or '')[:40])
            elif fn == 'get_code_neighbors':
                retrieval.append((a.get('node') or '')[:40])
            elif fn == 'run_command':
                cmd = a.get('command') or ''
                if re.search(r'\.py', cmd) and re.search(r'python|pytest', cmd):
                    repro = True
                if re.search(r'pytest|unittest|assert', cmd):
                    test_run = True
            o = s.get('observation'); oc = o.get('content') if isinstance(o, dict) else o
            if isinstance(oc, str) and ('"status": "error"' in oc or 'rejected' in oc.lower()
                                        or 'corrupt' in oc.lower() or 'no match' in oc.lower()):
                recovery += 1
    return {'repair_files': frozenset(repair_files),
            'patch_toks': _toks(' '.join(source_bodies)),
            'retr_syms': frozenset(retrieval),
            'verified': (repro or test_run), 'recovery': recovery,
            'n_calls': V2[trace_name]['n_calls'],
            'sup_tokens': RM.get(trace_name, {}).get('supervised_tokens', 0),
            'rendered': RM.get(trace_name, {}).get('rendered_training_tokens', 0)}


def jaccard(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def same_cluster(x, y):
    """Near-duplicate iff SAME repair-file set AND similar patch body AND similar retrieval
    evidence. Patch-alone would over-merge distinct strategies; retrieval-alone is too weak."""
    return (x['repair_files'] == y['repair_files']
            and jaccard(x['patch_toks'], y['patch_toks']) >= 0.8
            and jaccard(x['retr_syms'], y['retr_syms']) >= 0.5)


def main():
    strict = [t for t, r in V2.items() if r['strict_candidate']]
    strict_tasks = {V2[t]['task'] for t in strict}
    reveal_pool = [t for t, r in V2.items() if r['contains_source_reveal']]

    # (b) source review -- prioritize tasks absent from strict
    reclaimed, kept_out = [], []
    review = {}
    pri = sorted(reveal_pool, key=lambda t: (V2[t]['task'] in strict_tasks, V2[t]['task']))
    for t in pri:
        ok, detail = review_source_reveal(t)
        review[t] = {'reclaimable': ok, 'task': V2[t]['task'], 'task_in_strict': V2[t]['task'] in strict_tasks,
                     'n_genuine': len(detail['genuine']), 'n_fp': len(detail['fp'])}
        # only reclaim if ALSO integrity-clean apart from the (false) source flag
        integrity_ok = (V2[t]['n_garbage'] == 0 and V2[t]['clean_submit'] and V2[t]['obs_mismatch'] == 0)
        if ok and integrity_ok:
            reclaimed.append(t)
        else:
            kept_out.append(t)
    pool = sorted(set(strict) | set(reclaimed))

    # (c) dedup within task+snapshot (snapshot ~ task here: one base_commit per task)
    by_task = defaultdict(list)
    for t in pool:
        by_task[V2[t]['task']].append(t)
    selected, clusters_report, reserve = [], [], []
    for task, traces in by_task.items():
        sigs = {t: signatures(t) for t in traces}
        # greedy cluster by strategy-aware near-duplicate test
        clusters = []
        for t in traces:
            placed = False
            for cl in clusters:
                if same_cluster(sigs[t], sigs[cl[0]]):
                    cl.append(t); placed = True; break
            if not placed:
                clusters.append([t])
        # representative per cluster: tightest grounded+verified (verified desc, n_calls asc, sup asc)
        chosen = []
        for cl in clusters:
            cl_sorted = sorted(cl, key=lambda t: (not sigs[t]['verified'], sigs[t]['n_calls'], sigs[t]['sup_tokens']))
            rep = cl_sorted[0]
            chosen.append(rep)
            # preserve a DISTINCT recovery example if one exists and differs from rep
            rec = next((t for t in cl_sorted[1:] if sigs[t]['recovery'] > sigs[rep]['recovery'] and sigs[t]['recovery'] >= 1), None)
            if rec:
                chosen.append(rec)
            reserve.extend([t for t in cl if t not in (rep, rec)])
            clusters_report.append({'task': task, 'size': len(cl), 'rep': rep, 'recovery_extra': rec,
                                    'members': cl})
        # cap 8 (ceiling): prefer verified+tight, keep diversity of clusters first
        chosen = sorted(set(chosen), key=lambda t: (not sigs[t]['verified'], sigs[t]['n_calls']))[:8]
        selected.extend(chosen)

    sel_by_task = Counter(V2[t]['task'] for t in selected)
    sup_by_task = defaultdict(int)
    for t in selected:
        sup_by_task[V2[t]['task']] += RM.get(t, {}).get('supervised_tokens', 0)
    out = {
        'strict_candidates': len(strict), 'strict_tasks': len(strict_tasks),
        'source_reveal_pool': len(reveal_pool), 'reclaimed_FP': len(reclaimed),
        'reclaimed_list': reclaimed, 'kept_out_source_dependent': len(kept_out),
        'pool_after_review': len(pool),
        'selected': len(selected), 'selected_tasks': len(sel_by_task),
        'selected_by_task': dict(sel_by_task.most_common()),
        'supervised_tokens_by_task': dict(sorted(sup_by_task.items(), key=lambda x: -x[1])),
        'reserve_count': len(set(reserve)),
        'selected_list': sorted(selected),
        'clusters': clusters_report,
        'source_review': review,
    }
    (ROOT / 'stageb_selection.json').write_text(json.dumps(out, indent=1, default=str))
    print(f'strict candidates: {len(strict)} / {len(strict_tasks)} tasks')
    print(f'source-reveal pool: {len(reveal_pool)}  -> reclaimed FP: {len(reclaimed)}  kept-out: {len(kept_out)}')
    if reclaimed:
        print('  reclaimed:', [(t, V2[t]["task"]) for t in reclaimed])
    print(f'pool after review: {len(pool)}')
    print(f'SELECTED (post-dedup, cap8): {len(selected)} over {len(sel_by_task)} tasks  reserve={len(set(reserve))}')
    print('  selected by task:', dict(sel_by_task.most_common()))
    print('  supervised tokens by task (prov-mask, pre B0/B2):')
    tot = sum(sup_by_task.values())
    for k, v in sorted(sup_by_task.items(), key=lambda x: -x[1]):
        print(f'    {k:16s} {v:7d}  ({100*v//max(1,tot):2d}%)  n={sel_by_task[k]}')
    print(f'  TOTAL supervised tokens (prov-mask): {tot}')
    print(f'-> stageb_selection.json')


if __name__ == '__main__':
    main()
