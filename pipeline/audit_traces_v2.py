"""Pass-1 machine audit (v2) of the 219 kept Type-2 repair traces.

Supersedes audit_traces.py, which had confirmed defects: it (a) reported a max-by-prompt
request length that underestimated the true max and was mislabelled a training length,
(b) mis-detected shell source-reads (false pos on `ls|grep repr`, false neg on
`tail test_*.py`, heredoc-as-interpreter blind spot), (c) used a guessed tool schema
(rejected the valid edit_file `allow_multiple`, accepted invalid missing-required shapes),
and (d) imported language tiers that counted tool-arg text as if it were reasoning.

v2 principles:
  * NOTHING is pruned. Every trace gets per-call and per-reasoning-span curation SIGNALS
    plus a provisional triage; the keep/mask/excise decisions feed the pass-2 render+mask
    gate and an evidence-based human review -- they are not auto-exclusions.
  * Validity is checked per call against the REAL package schema (swegemma/tools/*.py),
    required vs optional args. A failed call is categorised: valid / invalid-missing-arg /
    garbage(template-bleed or unknown tool). Whether it ERRORED (observation status) is
    recorded, because an invalid call that errored then got corrected is recovery data
    (mask the span), whereas token-bleed must be EXCISED (masking leaves corrupt context),
    and a missing/unmatched observation is an integrity defect.
  * Source-reveal (the graph-only faithfulness lens) tracks files the trace CREATED and
    exempts reads of those; flags grep only with a file operand or -r/-R; flags
    cat/head/tail/sed-n/etc only on a non-created file operand; scans interpreter heredocs
    (python -/bash <<EOF) for in-body reads. It reports `contains_source_reveal` as a
    boolean SIGNAL, not a faithfulness verdict -- whether the shell exposed repair-relevant
    source is left to review.
  * Language is scored over the REASONING channel only (never tool args), as a residual
    SIGNAL, explicitly NOT a reasoning-quality score and never used to edit/translate text.
  * Length: `recorded_request_tokens` = max over steps of (prompt+completion) [true max].
    `rendered_training_tokens` is DEFERRED to the render gate; no window claim is made here.

Heuristic by design; every flagged command/call is recorded verbatim for human audit.
Usage:  python3 -I audit_traces_v2.py [dataset_dir]
Writes  audit_manifest_v2.jsonl  and  audit_summary_v2.json
"""
import argparse, json, re
from collections import Counter
from pathlib import Path

ALLOWED = {'run_command', 'edit_file', 'write_file', 'get_status', 'submit_patch',
           'get_code_neighbors', 'search_similar_code', 'get_code_subgraph'}
GRAPH = {'search_similar_code', 'get_code_neighbors', 'get_code_subgraph'}
# real schema from swegemma/tools/{workspace,execution,graph}.py
REQUIRED = {
    'run_command': {'command'}, 'edit_file': {'filepath', 'old_string', 'new_string'},
    'write_file': {'filepath', 'content'}, 'get_status': set(), 'submit_patch': set(),
    'search_similar_code': {'query'}, 'get_code_neighbors': {'node'}, 'get_code_subgraph': {'nodes'},
}
OPTIONAL = {
    'edit_file': {'allow_multiple'}, 'search_similar_code': {'k'},
    'get_code_neighbors': {'edge_type', 'max_neighbors'},
}
TEMPLATE_BLEED = re.compile(r'<\|?tool_call|tool_call\|>|<\|?channel|channel\|>|'
                            r'<\|?tool_response|<\|"|"\|>|<\|turn|<\|')
USABLE_CTX, HARD_CTX = 28000, 32768

READ_PY = re.compile(r'\b(open|read|readlines|readline|inspect|getsource|getfile|__file__|'
                     r'linecache|\bdir\s*\(|getattr|vars\s*\(|help\s*\(|ast\.|pathlib)\b')


def heredoc_spans(cmd):
    """Yield (consumer_token, body, redirected_to_file) for each heredoc in cmd."""
    out = []
    for m in re.finditer(r"<<-?\s*[\"']?(\w+)[\"']?\n(.*?)\n\s*\1\b", cmd, flags=re.S):
        start = cmd.rfind('\n', 0, m.start())
        line_head = cmd[(start + 1 if start >= 0 else 0):m.start()]
        # consumer = first token on the line that holds the <<
        prior = cmd[:m.start()]
        seg = re.split(r'[|&;]', prior)[-1].strip()
        consumer = (seg.split() or [''])[0]
        redir = bool(re.search(r'>>?\s*\S', line_head) or re.search(r'>>?\s*\S', seg))
        out.append((consumer, m.group(2), redir))
    return out


def created_files(steps):
    """Paths the trace wrote: write_file filepaths + run_command redirect/tee/heredoc targets."""
    created = set()
    for s in steps:
        for tc in (s.get('tool_calls') or []):
            fn = tc.get('function_name') or tc.get('name') or ''
            a = tc.get('arguments') if isinstance(tc.get('arguments'), dict) else {}
            if fn == 'write_file' and isinstance(a.get('filepath'), str):
                created.add(a['filepath']); created.add(Path(a['filepath']).name)
            if fn == 'run_command':
                c = a.get('command') or a.get('cmd') or ''
                for t in re.findall(r'>>?\s*([^\s|&;<>]+)', c):
                    created.add(t); created.add(Path(t).name)
                for t in re.findall(r'\btee\s+(?:-a\s+)?([^\s|&;<>]+)', c):
                    created.add(t); created.add(Path(t).name)
    return created


def is_created(operand, created):
    o = operand.strip().strip('"\'')
    return o in created or Path(o).name in created


def classify_command(cmd, created):
    """Return list of (kind, example) source-reveal segments. Reads of created files exempt."""
    hits = []
    # 1) interpreter heredocs: python -/bash/sh <<EOF that READS source in-body
    hbodies_consumed = []
    for consumer, body, redir in heredoc_spans(cmd):
        if not redir and re.match(r'(python[0-9.]*|python|bash|sh|perl|ruby|node)$', consumer or ''):
            if READ_PY.search(body):
                hits.append(('heredoc_exec_read', (consumer + ' <<EOF (reads source)')))
            hbodies_consumed.append(body)
    # strip heredoc bodies so their payload doesn't double-trigger below
    c = re.sub(r"<<-?\s*[\"']?(\w+)[\"']?.*?^\s*\1\b", ' <<H> ', cmd, flags=re.S | re.M)
    c = re.sub(r"<<-?\s*[\"']?\w+[\"']?.*$", ' <<H> ', c, flags=re.S)  # unterminated
    # 2) grep/rg/ag: reveal only with a FILE operand or recursive -r/-R (prints source lines)
    for m in re.finditer(r'(?:^|[|&;(]\s*)(e?grep|fgrep|rg|ag)\b([^|&;]*)', c):
        rest = m.group(2)
        flags = ' '.join(re.findall(r'(?<!\S)-\w+', rest))
        if re.search(r'-\w*[lLcq]', flags) and not re.search(r'-\w*[rR]', flags):
            continue  # filenames/counts only
        recursive = bool(re.search(r'-\w*[rR]', flags))
        operands = [t for t in re.findall(r'(?<!\S)(?!-)[^\s|&;]+', rest) if not t.startswith('-')]
        # first operand is the PATTERN; file operands are the rest
        file_ops = operands[1:]
        if recursive or any(('/' in o or '.' in o) and not is_created(o, created) for o in file_ops):
            hits.append(('grep', m.group(0).strip()[:110]))
    # 3) pager/dumpers reading a non-created file operand
    for m in re.finditer(r'(?:^|[|&;(]\s*)(cat|less|more|bat|nl|od|xxd|strings|head|tail)\b([^|&;>]*)', c):
        rest = m.group(2)
        if '<<H>' in rest:
            continue
        ops = [t for t in re.findall(r'(?<!\S)(?!-)[^\s|&;]+', rest)
               if ('/' in t or re.search(r'\.\w+$', t))]
        if any(not is_created(o, created) for o in ops) and not re.search(r'>>?', rest):
            hits.append((m.group(1), m.group(0).strip()[:110]))
    # 4) sed -n ... p on a non-created file (not -i edit)
    for m in re.finditer(r'(?:^|[|&;(]\s*)sed\b([^|&;]*)', c):
        seg = m.group(1)
        if '-i' in seg or '<<H>' in seg:
            continue
        ops = [t for t in re.findall(r'(?<!\S)(?!-)[^\s|&;]+', seg) if ('/' in t or re.search(r'\.\w+$', t))]
        if re.search(r'-n', seg) and re.search(r'\dp|,\s*\$?p|\bp\b', seg) and any(not is_created(o, created) for o in ops):
            hits.append(('sed', ('sed' + seg).strip()[:110]))
    # 5) python -c introspection / reads
    for m in re.finditer(r'python[0-9.]*\s+-c\b(.*?)($|[|&;])', c, flags=re.S):
        if READ_PY.search(m.group(1)):
            hits.append(('py_introspect', ('python -c' + m.group(1)).strip()[:110]))
    # 6) find -exec reader
    if re.search(r'\bfind\b[^|&;]*-exec\s*(cat|grep|sed|head|tail|less|more)\b', c):
        hits.append(('find_exec', 'find -exec read'))
    return hits


def obs_text(step):
    o = step.get('observation')
    return o.get('content') if isinstance(o, dict) else (o if isinstance(o, str) else None)


def obs_status(txt):
    if not txt:
        return 'none'
    low = txt[:400].lower()
    if '"status": "ok"' in low or "'status': 'ok'" in low:
        return 'ok'
    if '"status": "error"' in low or 'error' in low or 'rejected' in low or 'not found' in low \
            or 'corrupt' in low or 'no match' in low or 'does not exist' in low:
        return 'error'
    return 'unknown'


def search_productive(txt):
    if not txt:
        return False
    try:
        d = json.loads(txt)
        r = d.get('results') if isinstance(d, dict) else None
        if isinstance(r, list):
            return any(isinstance(x, dict) and (x.get('code') or '').strip() for x in r)
    except Exception:
        return bool(re.search(r'"code"\s*:\s*"[^"]', txt))
    return False


NONLATIN = re.compile(r'[^\x00-ɏ\s‐-…]')


def reasoning_residual(msg):
    return len(NONLATIN.findall(msg or ''))


def audit(path, difficulty):
    data = json.loads(path.read_text())
    steps = data.get('steps', [])
    name = path.name
    run, task, samp = (name[:-5].split('__') + ['', '', ''])[:3]
    repo = task.split('_')[0] if '_' in task else 'unknown'
    created = created_files(steps)

    calls = []          # per-call record
    reveal = []
    n_graph = n_prod = 0
    submit_exact = submit_variant = 0
    last_tool_idx = -1
    first_submit_i = None
    obs_mismatch = 0
    reason_resid_total = reason_resid_max = 0
    n_reasoning_spans = 0

    agent_idx = 0
    for i, s in enumerate(steps):
        if s.get('source') != 'agent':
            continue
        tcs = s.get('tool_calls') or []
        if isinstance(s.get('message'), str) and s['message'].strip():
            r = reasoning_residual(s['message'])
            reason_resid_total += r
            reason_resid_max = max(reason_resid_max, r)
            n_reasoning_spans += 1
        # observations available to this step = step.observation + following system '?' carriers
        n_obs = 1 if s.get('observation') is not None else 0
        j = i + 1
        while j < len(steps) and steps[j].get('source') == 'system' \
                and (steps[j].get('extra') or {}).get('event_type') != 'continuation_nudge':
            if steps[j].get('observation') is not None or steps[j].get('message'):
                n_obs += 1
            j += 1
        if tcs and n_obs < len(tcs):
            obs_mismatch += (len(tcs) - n_obs)
        for ci, tc in enumerate(tcs):
            fn = tc.get('function_name') or tc.get('name') or ''
            a = tc.get('arguments') if isinstance(tc.get('arguments'), dict) else {}
            keys = set(a.keys())
            bleed = any(TEMPLATE_BLEED.search(str(k)) for k in keys) \
                or any(isinstance(v, str) and TEMPLATE_BLEED.search(v) for v in a.values()) \
                or TEMPLATE_BLEED.search(fn)
            is_submit = bool(re.fullmatch(r'submit[_]?patch', fn, re.I))
            if fn == 'submit_patch':
                submit_exact += 1
            elif is_submit:
                submit_variant += 1
            # categorise
            if bleed:
                cat = 'garbage_bleed'
            elif fn not in ALLOWED:
                cat = 'garbage_name' if not is_submit else 'garbage_name'
            else:
                req = REQUIRED[fn]
                allowed_keys = req | OPTIONAL.get(fn, set())
                if not req <= keys:
                    cat = 'invalid_missing_arg'
                elif not keys <= allowed_keys:
                    cat = 'invalid_extra_arg'
                else:
                    cat = 'valid'
            stat = obs_status(obs_text(s)) if ci == 0 else 'n/a_multicall'
            calls.append({'step_id': s.get('step_id'), 'fn': fn[:60], 'cat': cat,
                          'obs': stat, 'keys': sorted(map(str, keys))[:6]})
            if cat == 'valid' and fn == 'run_command':
                last_tool_idx = agent_idx
                c = a.get('command') or a.get('cmd') or ''
                for kind, ex in classify_command(c, created):
                    reveal.append({'step_id': s.get('step_id'), 'kind': kind, 'cmd': ex})
            if fn in GRAPH:
                n_graph += 1
                if fn == 'search_similar_code' and search_productive(obs_text(s)):
                    n_prod += 1
            if is_submit and first_submit_i is None:
                first_submit_i = agent_idx
            if fn in ALLOWED or is_submit:
                last_tool_idx = agent_idx
        agent_idx += 1

    # token length (recorded) -- true max of prompt+completion
    sums = [s['metrics'].get('prompt_tokens', 0) + s['metrics'].get('completion_tokens', 0)
            for s in steps if s.get('source') == 'agent' and isinstance(s.get('metrics'), dict)]
    prompts = [s['metrics'].get('prompt_tokens', 0)
               for s in steps if s.get('source') == 'agent' and isinstance(s.get('metrics'), dict)]
    recorded_request_tokens = max(sums) if sums else 0
    max_prompt = max(prompts) if prompts else 0

    n_garbage = sum(1 for c in calls if c['cat'].startswith('garbage'))
    n_invalid = sum(1 for c in calls if c['cat'].startswith('invalid'))
    n_invalid_errored = sum(1 for c in calls if c['cat'].startswith('invalid') and c['obs'] == 'error')
    # clean submit = exactly one exact submit_patch, nothing after it, no variants
    post_submit = 0
    if first_submit_i is not None:
        post_submit = max(0, last_tool_idx - first_submit_i)
    clean_submit = (submit_exact == 1 and submit_variant == 0 and post_submit == 0)

    contains_reveal = len(reveal) > 0
    # provisional triage (NOT a prune): faithfulness + integrity only. Language is handled
    # SEPARATELY by span-masking in the render gate and is NOT a gate here (a single foreign
    # char is not a quality defect). Reasoning residual is reported as its own signal below.
    strict_candidate = (not contains_reveal and n_garbage == 0 and clean_submit
                        and obs_mismatch == 0)
    review_reasons = []
    if contains_reveal:
        review_reasons.append('source_reveal')
    if n_garbage:
        review_reasons.append(f'garbage_calls({n_garbage})')
    if n_invalid:
        review_reasons.append(f'invalid_calls({n_invalid};{n_invalid_errored}_errored)')
    if not clean_submit:
        review_reasons.append('no_clean_submit' if submit_exact == 0 else 'submit_irregular')
    if obs_mismatch:
        review_reasons.append(f'obs_mismatch({obs_mismatch})')
    if reason_resid_total > 0:
        review_reasons.append(f'reasoning_nonlatin({reason_resid_total})')
    if recorded_request_tokens > HARD_CTX:
        review_reasons.append(f'recorded_over_hard({recorded_request_tokens})')

    return {
        'trace': name, 'run': run, 'task': task, 'repo': repo, 'difficulty': difficulty,
        'n_calls': len(calls), 'call_cats': dict(Counter(c['cat'] for c in calls)),
        'n_garbage': n_garbage, 'n_invalid': n_invalid, 'n_invalid_errored': n_invalid_errored,
        'submit_exact': submit_exact, 'submit_variant': submit_variant,
        'post_submit_tools': post_submit, 'clean_submit': clean_submit,
        'obs_mismatch': obs_mismatch,
        'contains_source_reveal': contains_reveal, 'n_source_reveal': len(reveal),
        'source_reveal': reveal[:30],
        'n_graph_calls': n_graph, 'n_search_productive': n_prod,
        'reasoning_nonlatin_total': reason_resid_total, 'reasoning_nonlatin_max_span': reason_resid_max,
        'n_reasoning_spans': n_reasoning_spans,
        'recorded_request_tokens': recorded_request_tokens, 'max_prompt_tokens': max_prompt,
        'rendered_training_tokens': None,   # DEFERRED to render gate
        'strict_candidate': strict_candidate, 'review_reasons': review_reasons,
        'bad_calls': [c for c in calls if c['cat'] != 'valid'][:20],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset_dir', nargs='?', default=str(Path(__file__).resolve().parent), type=Path)
    a = ap.parse_args()
    root = a.dataset_dir
    files = sorted((root / 'kept_traces').glob('*.json'))
    diff = {t['task']: t['difficulty'] for t in json.loads((root / 'MANIFEST.json').read_text())['tasks']}
    rows = []
    for f in files:
        task = f.name[:-5].split('__')[1] if '__' in f.name else '?'
        rows.append(audit(f, diff.get(task, '?')))
    with (root / 'audit_manifest_v2.jsonl').open('w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')

    sc = [r for r in rows if r['strict_candidate']]
    by_task = Counter(r['task'] for r in sc)
    reason = Counter(x.split('(')[0] for r in rows for x in r['review_reasons'])
    reveal_n = sum(1 for r in rows if r['contains_source_reveal'])
    garbage_n = sum(1 for r in rows if r['n_garbage'])
    recov = sum(1 for r in rows if r['n_invalid_errored'] and r['n_garbage'] == 0)
    rr = sorted(r['recorded_request_tokens'] for r in rows)
    def pct(p): return rr[min(len(rr) - 1, int(len(rr) * p))]
    def lang_bucket(r):
        t = r['reasoning_nonlatin_total']
        return 'en(0)' if t == 0 else 'light(1-20)' if t <= 20 else 'medium(21-150)' if t <= 150 else 'heavy(>150)'
    lang_all = Counter(lang_bucket(r) for r in rows)
    lang_strict = Counter(lang_bucket(r) for r in sc)
    summary = {
        'total': len(rows), 'strict_candidates': len(sc),
        'strict_candidate_tasks': len(by_task), 'strict_by_task': dict(by_task.most_common()),
        'strict_by_difficulty': dict(Counter(r['difficulty'] for r in sc)),
        'contains_source_reveal': reveal_n, 'has_garbage_calls': garbage_n,
        'traces_with_recoverable_errored_invalid(no_garbage)': recov,
        'review_reason_counts': dict(reason.most_common()),
        'reasoning_lang_all': dict(lang_all), 'reasoning_lang_strict_candidates': dict(lang_strict),
        'recorded_request_tokens_p50': pct(.5), 'p90': pct(.9), 'max': rr[-1],
        'recorded_over_hard_ctx': sum(1 for x in rr if x > HARD_CTX),
        'note': 'recorded_request_tokens is a PROXY (true max request). rendered_training_tokens '
                'is computed only by the pass-2 render gate. No context-window claim yet.',
    }
    (root / 'audit_summary_v2.json').write_text(json.dumps(summary, indent=2))
    print(f'=== AUDIT v2 :: {len(rows)} traces (nothing pruned) ===')
    print(f'STRICT graph-only candidates: {len(sc)} over {len(by_task)} tasks  {dict(by_task.most_common())}')
    print(f'  by difficulty: {dict(Counter(r["difficulty"] for r in sc))}')
    print(f'contains_source_reveal: {reveal_n} | has_garbage_calls: {garbage_n} | '
          f'recoverable errored-invalid (no garbage): {recov}')
    print(f'review-reason counts: {dict(reason.most_common())}')
    print(f'reasoning language (ALL):    {dict(lang_all)}')
    print(f'reasoning language (STRICT): {dict(lang_strict)}')
    print(f'recorded_request_tokens p50={summary["recorded_request_tokens_p50"]} '
          f'p90={summary["p90"]} max={summary["max"]} (>32768: {summary["recorded_over_hard_ctx"]})  [PROXY]')
    print(f'-> audit_manifest_v2.jsonl + audit_summary_v2.json')


if __name__ == '__main__':
    main()
