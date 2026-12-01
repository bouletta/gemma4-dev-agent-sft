"""B2 qualitative language/quality review of reasoning spans, judged by the Gemma 31B
teacher (NOT an external service: a keep/mask judge influences supervision, so it stays in
the Gemma family per competition/licensing reasoning -- see memory competition-external-model-rules).

For each supervised reasoning span in the Stage-B selected set, the judge sees the TASK and
the agent's work SO FAR plus the action this span led to -- NEVER the eventual solution
(no hindsight) -- and answers: intelligible? grounded in info available then? explains the
action? merely repetitive/restating code? Verdict KEEP / MASK / UNCERTAIN; reason logged.
UNCERTAIN defaults to no reasoning supervision (valid tool-call targets are kept regardless).

Residual non-Latin only PRIORITIZES which spans to inspect; it never decides supervision.
Default subset = all flagged (residual>0) + a stratified sample of clean spans.

Run (pod up, tunnel serving the 31B at MODEL_PROXY_URL):
  ./bin/python b2_language_judge.py --subset flagged+sample --concurrency 8
Writes b2_decisions.json. Use --dry-run to build/inspect prompts with NO pod call.
"""
import argparse, asyncio, json, os, re, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NONLATIN = re.compile(r'[^\x00-ɏ\s‐-…]')
SEL = json.loads((ROOT / 'stageb_selection.json').read_text())['selected_list']


def spans_for_trace(trace_name):
    """Return list of spans for supervised reasoning, with NO-HINDSIGHT context (only turns
    strictly before this span). The span's OWN action carries COMPLETE arguments; preceding
    observations are kept generously so grounding/action-compatibility can actually be judged
    (abridged evidence must not be mistaken for hallucination -> packet budget applied in the
    prompt, and the judge returns UNCERTAIN if evidence is insufficient)."""
    import sys; sys.path.insert(0, str(ROOT))
    import render_mask as R
    tr = json.loads((ROOT / 'kept_traces' / trace_name).read_text())
    msgs, meta = R.trace_to_messages(tr)
    task = next((m['content'] for m in msgs if m['role'] == 'user'), '')[:3000]
    hist = []
    out = []
    ord_ = -1
    for m in msgs:
        role = m.get('role')
        if role == 'assistant' and m.get('reasoning') and m.get('tool_calls'):
            ord_ += 1
            action_full = '; '.join(f"{c['function']['name']}({json.dumps(c['function']['arguments'])})"
                                    for c in m['tool_calls'])
            if ord_ not in meta['truncated_reasoning']:
                out.append({'ord': ord_, 'reasoning': m['reasoning'], 'action': action_full,
                            'context': list(hist), 'residual': len(NONLATIN.findall(m['reasoning']))})
            hist.append(('prior_reasoning', m['reasoning'][:500]))
            hist.append(('prior_action', '; '.join(f"{c['function']['name']}({json.dumps(c['function']['arguments'])[:300]})" for c in m['tool_calls'])))
        elif role == 'tool':
            hist.append(('observation', str(m.get('content', ''))[:1400]))
        elif role == 'assistant' and m.get('content'):
            hist.append(('assistant_text', m['content'][:400]))
    return task, out


RUBRIC_VERSION = 'v2'
CTX_BUDGET_CHARS = 16000

JUDGE_SYS = (
    "You review ONE reasoning step from a coding agent and decide if it is a suitable SUPERVISED "
    "training target. You see the task and the agent's work SO FAR and the full action this step "
    "led to. You NEVER see the final solution; do not assume the step was correct because the task "
    "was eventually solved. Judge only this step.\n"
    "RULES:\n"
    "1. ENGLISH NARRATIVE REQUIRED. The reasoning's own prose must be in English. If the narrative "
    "is written in another language (Korean, Chinese, etc.) — even if coherent and grounded — the "
    "verdict is MASK. (Quoting non-English SOURCE: string literals, identifiers, test inputs, "
    "observed program output, box-drawing characters, is NOT a language violation.)\n"
    "2. GROUNDING (quality, separate from language). English reasoning must be grounded in evidence "
    "available so far — but a QUALIFIED hypothesis followed by a discriminating check is NOT "
    "hallucination. Only MASK for grounding if the step asserts specifics it could not have known.\n"
    "3. ACTION COMPATIBILITY, not immediate execution. The action need not be the final edit: "
    "planning an edit and then calling get_status, inspecting a prerequisite, or running a relevant "
    "verification is COMPATIBLE. MASK only if the action plainly contradicts the reasoning.\n"
    "4. INSUFFICIENT PACKET -> UNCERTAIN. If the evidence shown cannot support a grounding/"
    "compatibility judgment (it may have been abridged), return UNCERTAIN — do NOT call it "
    "hallucination. Language can always be judged from the step text itself.")


def judge_prompt(task, span):
    # keep most-recent context within a char budget; note truncation so the judge can UNCERTAIN
    ctx_lines, used, dropped = [], 0, 0
    for k, t in reversed(span['context']):
        line = f'[{k}] {t}'
        if used + len(line) > CTX_BUDGET_CHARS:
            dropped += 1
            continue
        ctx_lines.append(line); used += len(line)
    ctx_lines.reverse()
    ctx = '\n'.join(ctx_lines) or '(start of task)'
    note = f'\n[NOTE: {dropped} earlier turn(s) omitted for length — if you need them to judge grounding, answer UNCERTAIN]' if dropped else ''
    return (
        f"TASK:\n{task}\n\n"
        f"WORK SO FAR (chronological, earlier omitted if long):{note}\n{ctx}\n\n"
        f"REASONING STEP UNDER REVIEW:\n{span['reasoning']}\n\n"
        f"THE FULL ACTION THIS STEP LED TO:\n{span['action']}\n\n"
        "Output STRICT JSON on one line:\n"
        '{"english_narrative":true/false,"grounded":true/false,"action_compatible":true/false,'
        '"pure_restatement":true/false,"packet_sufficient":true/false,'
        '"verdict":"KEEP"/"MASK"/"UNCERTAIN","reason":"one short sentence"}\n'
        "verdict: MASK if english_narrative is false, OR (packet_sufficient AND a clear grounding/"
        "compatibility failure OR pure_restatement). UNCERTAIN if english_narrative is true but the "
        "packet is insufficient to judge quality. Otherwise KEEP.")


def build_worklist(subset, seed=0):
    random.seed(seed)
    work = []
    for t in SEL:
        task, spans = spans_for_trace(t)
        flagged = [s for s in spans if s['residual'] > 0]
        clean = [s for s in spans if s['residual'] == 0]
        chosen = []
        if subset in ('flagged', 'flagged+sample', 'all'):
            chosen += flagged
        if subset == 'all':
            chosen += clean
        elif subset == 'flagged+sample':
            chosen += random.sample(clean, min(len(clean), max(1, len(clean) // 6)))  # ~1/6 stratified
        for s in chosen:
            work.append({'trace': t, 'task': task, 'span': s})
    return work


async def judge_one(client_call, item, sem, results):
    async with sem:
        prompt = judge_prompt(item['task'], item['span'])
        try:
            txt = await client_call(JUDGE_SYS, prompt)
            m = re.search(r'\{.*\}', txt, re.S)
            d = json.loads(m.group(0)) if m else {'verdict': 'UNCERTAIN', 'reason': 'unparseable'}
        except Exception as e:
            d = {'verdict': 'UNCERTAIN', 'reason': f'judge_error:{str(e)[:40]}'}
        d['residual'] = item['span']['residual']
        results.setdefault(item['trace'], {})[str(item['span']['ord'])] = d
        print(f"[{item['trace'][:34]} ord{item['span']['ord']}] {d.get('verdict')} r={item['span']['residual']}", flush=True)


async def main_async(a):
    import urllib.request
    url = os.environ.get('MODEL_PROXY_URL', 'http://127.0.0.1:8000/v1')
    key = os.environ.get('MODEL_PROXY_API_KEY', 'EMPTY')
    model = 'gemma-4-31b-it-qat-w4a16-ct'
    import aiohttp  # noqa

    async def client_call(sysmsg, prompt):
        import aiohttp
        payload = {'model': model, 'temperature': 0.0, 'max_tokens': 220,
                   'messages': [{'role': 'system', 'content': sysmsg}, {'role': 'user', 'content': prompt}]}
        async with aiohttp.ClientSession() as s:
            async with s.post(url + '/chat/completions', json=payload,
                              headers={'Authorization': 'Bearer ' + key}, timeout=120) as r:
                j = await r.json()
                return j['choices'][0]['message']['content']

    work = build_worklist(a.subset, a.seed)
    if a.limit:
        work = work[:a.limit]
    print(f'worklist: {len(work)} spans ({a.subset}) over {len(SEL)} traces', flush=True)
    if a.dry_run:
        ex = work[len(work) // 2]
        print('\n--- SAMPLE JUDGE PROMPT (dry run, no pod) ---')
        print('SYS:', JUDGE_SYS[:120], '...')
        print(judge_prompt(ex['task'], ex['span'])[:1600])
        print(f'\n(dry run: {len(work)} spans would be judged; no pod call made)')
        return
    # preflight pod
    req = urllib.request.Request(url + '/models', headers={'Authorization': 'Bearer ' + key})
    ids = [m['id'] for m in json.loads(urllib.request.urlopen(req, timeout=8).read())['data']]
    if model not in ids:
        raise SystemExit(f'pod not serving {model} (got {ids})')
    sem = asyncio.Semaphore(a.concurrency)
    results = {}
    await asyncio.gather(*[judge_one(client_call, it, sem, results) for it in work])
    from collections import Counter
    verdicts = Counter(d['verdict'] for tr in results.values() for d in tr.values())
    main_out = ROOT / 'b2_decisions.json'
    if main_out.is_file():  # preserve prior verdicts (versioned); never overwrite silently
        prev = json.loads(main_out.read_text())
        pv = prev.get('rubric_version', 'v1')
        (ROOT / f'b2_decisions_{pv}.json').write_text(json.dumps(prev, indent=1))
        print(f'preserved previous verdicts -> b2_decisions_{pv}.json')
    main_out.write_text(json.dumps(
        {'rubric_version': RUBRIC_VERSION, 'subset': a.subset, 'ctx_budget_chars': CTX_BUDGET_CHARS,
         'verdicts': dict(verdicts), 'decisions': results}, indent=1))
    print(f'\n[{RUBRIC_VERSION}] verdicts: {dict(verdicts)}  -> b2_decisions.json')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subset', default='flagged+sample', choices=['flagged', 'flagged+sample', 'all'])
    ap.add_argument('--concurrency', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0, help='smoke-test: judge only first N spans')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    asyncio.run(main_async(a))


if __name__ == '__main__':
    main()
