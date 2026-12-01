"""Native render + loss-mask gate (pass 2), stage A: PROVENANCE mask + assertions.

Renders each ATIF trace into the pinned 31B template (render_fixtures.json) and builds a
token-level loss mask that supervises ONLY model-generated spans (thought-channel reasoning
+ tool_call blocks + final assistant content) and masks everything else (bos, system turn,
tool declarations, user turn, turn markers, tool_response blocks, continuation nudges, and
truncated-then-nudged reasoning per the approved default).

Honored invariants:
  * Per-trace system/user come FROM THE TRACE verbatim (6tasks_x20 used an older system
    prompt; we never substitute today's system.md). Only identity_suffix + tools are pinned
    framework boilerplate (documented normalization in render_fixtures.json).
  * Observations are gathered across the agent step + trailing non-nudge `system` carriers,
    so multi-call steps keep every result (role:tool, id-matched).
  * NO observation token may receive loss. Asserted.

This is the provenance layer. The curation layer (mask invalid/garbage calls per
audit_manifest_v2, mask language-unusable reasoning spans) stacks on top and is NOT applied
here. rendered_training_tokens is produced for every trace.

Usage: python3 -I render_mask.py [--limit N] [--trace NAME] [--dump NAME]
"""
import argparse, json, re
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
TOKDIR = ROOT.parent.parent / 'type1_dataset/assets/tokenizers/gemma-4-31b-it-qat-w4a16-ct-v2'
FIX = json.loads((ROOT / 'render_fixtures.json').read_text())

RE_THOUGHT = re.compile(r'<\|channel>thought\n.*?\n<channel\|>', re.S)
RE_CALL = re.compile(r'<\|tool_call>call:.*?<tool_call\|>', re.S)
RE_TRESP = re.compile(r'<\|tool_response>.*?<tool_response\|>', re.S)

# --- B0 curation: per-call validity against the REAL swegemma schema ---
ALLOWED = {'run_command', 'edit_file', 'write_file', 'get_status', 'submit_patch',
           'get_code_neighbors', 'search_similar_code', 'get_code_subgraph'}
REQUIRED = {'run_command': {'command'}, 'edit_file': {'filepath', 'old_string', 'new_string'},
            'write_file': {'filepath', 'content'}, 'get_status': set(), 'submit_patch': set(),
            'search_similar_code': {'query'}, 'get_code_neighbors': {'node'}, 'get_code_subgraph': {'nodes'}}
OPTIONAL = {'edit_file': {'allow_multiple'}, 'search_similar_code': {'k'},
            'get_code_neighbors': {'edge_type', 'max_neighbors'}}
TEMPLATE_BLEED = re.compile(r'<\|?tool_call|tool_call\|>|<\|?channel|channel\|>|<\|?tool_response|<\|"|"\|>|<\|turn|<\|')


def classify_call(fn, args):
    keys = set(args.keys()) if isinstance(args, dict) else set()
    if TEMPLATE_BLEED.search(fn) or any(TEMPLATE_BLEED.search(str(k)) for k in keys) \
            or any(isinstance(v, str) and TEMPLATE_BLEED.search(v) for v in (args.values() if isinstance(args, dict) else [])):
        return 'garbage'
    if re.fullmatch(r'submit[_]?patch', fn, re.I) and fn != 'submit_patch':
        return 'garbage'
    if fn not in ALLOWED:
        return 'garbage'
    if not REQUIRED[fn] <= keys:
        return 'invalid'
    if not keys <= (REQUIRED[fn] | OPTIONAL.get(fn, set())):
        return 'invalid'
    return 'valid'


_tok = None
def tok():
    global _tok
    if _tok is None:
        _tok = AutoTokenizer.from_pretrained(str(TOKDIR))
        _tok.chat_template = (TOKDIR / 'chat_template.jinja').read_text()
    return _tok


def trace_to_messages(trace):
    """ATIF -> (messages, meta). meta.truncated_reasoning = set of reasoning-span ORDINALS
    (0-based over agent steps that render a thought channel) to MASK (truncated-then-nudged)."""
    steps = trace['steps']
    sysm = next((s['message'] for s in steps if s.get('source') == 'system'
                 and (s.get('extra') or {}).get('event_type') == 'system_instruction'), None)
    if sysm is None:
        sysm = next((s['message'] for s in steps if s.get('source') == 'system'), '')
    usr = next((s['message'] for s in steps if s.get('source') == 'user'), '')
    messages = [{'role': 'system', 'content': sysm.rstrip('\n') + FIX['identity_suffix']},
                {'role': 'user', 'content': usr}]

    # index agent steps and detect which are immediately followed by a continuation_nudge
    def ev(s):
        return (s.get('extra') or {}).get('event_type')
    n = len(steps)
    reasoning_ord = -1
    truncated = set()
    final_text_present = False
    n_calls = n_obs = 0
    call_decisions = []   # 'valid'|'invalid' per tool_call in render (flatten) order
    quarantined_at = None
    i = 0
    while i < n:
        s = steps[i]
        if s.get('source') != 'agent':
            if ev(s) == 'continuation_nudge':
                messages.append({'role': 'system', 'content': s.get('message') or ''})
            i += 1
            continue
        tcs = s.get('tool_calls') or []
        # B0 quarantine: if ANY call this step is template-corruption/garbage, keep the clean
        # prefix (messages so far) and stop — do NOT stitch past the corruption.
        if any(classify_call(tc.get('function_name') or tc.get('name') or '',
                             tc.get('arguments') if isinstance(tc.get('arguments'), dict) else {}) == 'garbage'
               for tc in tcs):
            quarantined_at = s.get('step_id')
            break
        # does a continuation_nudge immediately follow this agent step (ignoring carriers)?
        j = i + 1
        while j < n and steps[j].get('source') == 'system' and ev(steps[j]) != 'continuation_nudge':
            j += 1
        nudged_next = (j < n and steps[j].get('source') == 'system' and ev(steps[j]) == 'continuation_nudge')
        if tcs:
            # this agent step renders a thought channel (has reasoning + tool_calls)
            if isinstance(s.get('message'), str) and s['message'].strip():
                reasoning_ord += 1
                if nudged_next:
                    truncated.add(reasoning_ord)
            # gather observations: step.observation (call 0) + trailing non-nudge system carriers
            obs = []
            if s.get('observation') is not None:
                obs.append(s['observation'])
            k = i + 1
            while k < n and steps[k].get('source') == 'system' and ev(steps[k]) != 'continuation_nudge':
                if steps[k].get('observation') is not None:
                    obs.append(steps[k]['observation'])
                elif steps[k].get('message'):
                    obs.append({'content': steps[k]['message']})
                k += 1
            tool_calls = []
            for ci, tc in enumerate(tcs):
                tcid = tc.get('tool_call_id') or f'call_{i}_{ci}'
                fn = tc.get('function_name') or tc.get('name') or 'unknown'
                aargs = tc.get('arguments') if isinstance(tc.get('arguments'), dict) else {}
                tool_calls.append({'id': tcid, 'type': 'function', 'function': {'name': fn, 'arguments': aargs}})
                call_decisions.append(classify_call(fn, aargs))  # 'valid' or 'invalid' (garbage quarantined above)
            amsg = {'role': 'assistant', 'tool_calls': tool_calls}
            if isinstance(s.get('message'), str) and s['message'].strip():
                amsg['reasoning'] = s['message']
            messages.append(amsg)
            n_calls += len(tool_calls)
            for ci, tc in enumerate(tool_calls):
                content = ''
                if ci < len(obs):
                    o = obs[ci]
                    content = o.get('content') if isinstance(o, dict) else (o if isinstance(o, str) else '')
                    n_obs += 1
                messages.append({'role': 'tool', 'tool_call_id': tc['id'], 'content': content or ''})
            i = i + 1
        else:
            # final text (or a bare-text agent step)
            if isinstance(s.get('message'), str) and s['message'].strip():
                messages.append({'role': 'assistant', 'content': s['message']})
                final_text_present = True
            i += 1
    meta = {'truncated_reasoning': truncated, 'final_text_present': final_text_present,
            'n_calls': n_calls, 'n_obs': n_obs, 'call_decisions': call_decisions,
            'quarantined_at': quarantined_at}
    return messages, meta


def render_and_mask(messages, meta, mask_reasoning_ords=frozenset(), supervise_final_text=True):
    t = tok()
    s = t.apply_chat_template(messages, tools=FIX['tools'], add_generation_prompt=False, tokenize=False)
    enc = t(s, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc['input_ids'], enc['offset_mapping']
    N = len(ids)
    sup_char = bytearray(len(s))  # 0/1 per char

    def mark(a, b):
        for x in range(a, b):
            sup_char[x] = 1

    # supervise thought channels (except truncated ordinals) and tool_call blocks
    for ord_, m in enumerate(RE_THOUGHT.finditer(s)):
        if ord_ not in meta['truncated_reasoning'] and ord_ not in mask_reasoning_ords:
            mark(m.start(), m.end())
    # B0: supervise only VALID tool_call blocks; mask invalid (errored) calls — keep them in
    # context but zero loss, so the model is not trained to emit malformed calls. RE_CALL
    # match order == flatten order of meta['call_decisions'].
    decisions = meta.get('call_decisions') or []
    for k, m in enumerate(RE_CALL.finditer(s)):
        if k < len(decisions) and decisions[k] != 'valid':
            continue
        mark(m.start(), m.end())
    # supervise final assistant content ONLY if the last message is assistant text (never a
    # tool message): delta of appending it (prefix-stable). Guards traces that end on a call.
    # Final assistant text is a SUPERVISED target too, so it needs explicit eligibility. It is
    # NOT reviewed by B2 (which only sees reasoning attached to tool calls), so callers that
    # haven't reviewed it must mask it (fail-closed): export passes supervise_final_text=False.
    last = messages[-1] if messages else {}
    if supervise_final_text and last.get('role') == 'assistant' and (last.get('content') or '').strip() and not last.get('tool_calls'):
        s_wo = t.apply_chat_template(messages[:-1], tools=FIX['tools'], add_generation_prompt=False, tokenize=False)
        if s.startswith(s_wo):
            mark(len(s_wo), len(s))
    # tool_response blocks must NOT be supervised even if nested logic slipped: force-mask
    for m in RE_TRESP.finditer(s):
        for x in range(m.start(), m.end()):
            sup_char[x] = 0

    # char-mask -> token-mask (token supervised iff fully inside a supervised char region)
    mask = [0] * N
    for idx, (a, b) in enumerate(offs):
        if b > a and all(sup_char[x] for x in range(a, b)):
            mask[idx] = 1
    return {'string': s, 'ids': ids, 'offsets': offs, 'mask': mask}


def assertions(r, meta):
    s, ids, offs, mask = r['string'], r['ids'], r['offsets'], r['mask']
    out = {}
    # A1: every tool_response token has mask 0
    bad_tr = 0
    for m in RE_TRESP.finditer(s):
        for idx, (a, b) in enumerate(offs):
            if a >= m.start() and b <= m.end() and mask[idx]:
                bad_tr += 1
    out['A1_tool_response_tokens_supervised'] = bad_tr
    # A2: prompt prefix (before first '<|turn>model') fully masked
    first_model = s.find('<|turn>model')
    pre = sum(1 for idx, (a, b) in enumerate(offs) if b <= first_model and mask[idx])
    out['A2_prefix_tokens_supervised'] = pre
    # A3: re-tokenization consistency (apply_chat_template tokenize=True input_ids == our encode)
    if r.get('_messages') is not None:
        enc2 = tok().apply_chat_template(r['_messages'], tools=FIX['tools'],
                                         add_generation_prompt=False, tokenize=True, return_dict=True)
        out['A3_retokenize_matches'] = (list(enc2['input_ids']) == list(ids))
    # A4: supervised tokens decode to only generated content (no 'response:' / system markers)
    sup_text = tok().decode([i for i, mk in zip(ids, mask) if mk])
    out['A4_leak_tool_response_marker'] = ('<|tool_response>' in sup_text) or ('response:' in sup_text and 'call:' not in sup_text[:0])
    out['A4_leak_turn_system'] = '<|turn>system' in sup_text
    # A5: multi-call observation retention
    out['A5_calls_vs_obs'] = (meta['n_calls'], meta['n_obs'])
    # A6: invalid (curation-masked) call blocks must have zero supervised tokens
    decisions = meta.get('call_decisions') or []
    bad_inv = 0
    for k, m in enumerate(RE_CALL.finditer(s)):
        if k < len(decisions) and decisions[k] != 'valid':
            for idx, (a, b) in enumerate(offs):
                if a >= m.start() and b <= m.end() and mask[idx]:
                    bad_inv += 1
    out['A6_invalid_call_tokens_supervised'] = bad_inv
    out['quarantined_at'] = meta.get('quarantined_at')
    out['supervised_tokens'] = sum(mask)
    out['total_tokens'] = len(ids)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--trace', default=None)
    ap.add_argument('--dump', default=None)
    a = ap.parse_args()
    files = sorted((ROOT / 'kept_traces').glob('*.json'))
    if a.trace:
        files = [ROOT / 'kept_traces' / a.trace]
    elif a.limit:
        # pick a spread: a multi-call, a nudge, a plain one
        def has_nudge(f):
            return any((s.get('extra') or {}).get('event_type') == 'continuation_nudge'
                       for s in json.loads(f.read_text())['steps'])
        def has_multi(f):
            return any(s.get('source') == 'agent' and len(s.get('tool_calls') or []) > 1
                       for s in json.loads(f.read_text())['steps'])
        nudge = next((f for f in files if has_nudge(f)), None)
        multi = next((f for f in files if has_multi(f)), None)
        pick = [p for p in [files[0], multi, nudge] if p]
        files = list(dict.fromkeys(pick))[:a.limit] or files[:a.limit]

    single = bool(a.trace or a.dump)
    if not single and not a.limit:
        # aggregate over ALL traces
        import statistics
        recs = []
        fails = {'A1': 0, 'A2': 0, 'A3': 0, 'A4': 0, 'A5_mismatch': 0, 'A6': 0}
        for f in files:
            tr = json.loads(f.read_text())
            msgs, meta = trace_to_messages(tr)
            r = render_and_mask(msgs, meta); r['_messages'] = msgs
            asrt = assertions(r, meta)
            c, o = asrt['A5_calls_vs_obs']
            if asrt['A1_tool_response_tokens_supervised']: fails['A1'] += 1
            if asrt['A2_prefix_tokens_supervised']: fails['A2'] += 1
            if not asrt.get('A3_retokenize_matches'): fails['A3'] += 1
            if asrt['A4_leak_tool_response_marker'] or asrt['A4_leak_turn_system']: fails['A4'] += 1
            if c != o: fails['A5_mismatch'] += 1
            if asrt['A6_invalid_call_tokens_supervised']: fails['A6'] += 1
            recs.append({'trace': f.name, 'rendered_training_tokens': len(r['ids']),
                         'supervised_tokens': asrt['supervised_tokens'],
                         'A1': asrt['A1_tool_response_tokens_supervised'], 'A2': asrt['A2_prefix_tokens_supervised'],
                         'A3': asrt.get('A3_retokenize_matches'), 'A5': [c, o]})
        (ROOT / 'render_manifest.jsonl').open('w').write('\n'.join(json.dumps(x) for x in recs) + '\n')
        L = sorted(x['rendered_training_tokens'] for x in recs)
        sup = [x['supervised_tokens'] for x in recs]
        def pc(p): return L[min(len(L) - 1, int(len(L) * p))]
        print(f'=== RENDER+MASK over {len(recs)} traces ===')
        print(f'ASSERTION FAILS: {fails}  (all want 0)')
        print(f'rendered_training_tokens: p50={pc(.5)} p90={pc(.9)} p99={pc(.99)} max={L[-1]}  >32768: {sum(1 for x in L if x>32768)}')
        print(f'supervised fraction: median {int(100*statistics.median(s/t for s,t in zip(sup,L)))}%')
        print(f'-> render_manifest.jsonl')
        return

    rows = []
    for f in files:
        tr = json.loads(f.read_text())
        msgs, meta = trace_to_messages(tr)
        r = render_and_mask(msgs, meta)
        r['_messages'] = msgs
        asrt = assertions(r, meta)
        rows.append((f.name, len(r['ids']), asrt))
        print(f'\n=== {f.name} ===')
        print(f'  rendered_training_tokens={len(r["ids"])}  supervised={asrt["supervised_tokens"]} '
              f'({100*asrt["supervised_tokens"]//max(1,len(r["ids"]))}%)')
        print(f'  A1 tool_response-supervised={asrt["A1_tool_response_tokens_supervised"]} (want 0)')
        print(f'  A2 prefix-supervised={asrt["A2_prefix_tokens_supervised"]} (want 0)')
        print(f'  A3 retokenize_matches={asrt.get("A3_retokenize_matches")} (want True)')
        print(f'  A4 leaks: tool_response_marker={asrt["A4_leak_tool_response_marker"]} turn_system={asrt["A4_leak_turn_system"]} (want False)')
        print(f'  A5 calls vs obs={asrt["A5_calls_vs_obs"]}  truncated_reasoning={sorted(meta["truncated_reasoning"])}')
        if a.dump and f.name == a.dump:
            s, ids, offs, mask = r['string'], r['ids'], r['offsets'], r['mask']
            sup = [i for i, m in zip(ids, mask) if m]
            print('  --- first 50 supervised tokens ---'); print('   ', repr(tok().decode(sup[:50])))
            print('  --- last 40 supervised tokens ---'); print('   ', repr(tok().decode(sup[-40:])))
            # show a masked tool_response sample
            mt = [i for i, m in zip(ids, mask) if not m]
            mtx = tok().decode(mt)
            k = mtx.find('<|tool_response>')
            print('  --- a masked tool_response sample ---'); print('   ', repr(mtx[k:k+120]))

    print(f'\nchecked {len(rows)} traces.')


if __name__ == '__main__':
    main()
