"""Stage-B export: tokenize the selected set with the FINAL loss mask (provenance + B0 call
curation + B2 reasoning review), rerun the length/mask assertions on the ACTUAL export, and
write an export manifest pinning fixtures/hashes/versions.

Final mask per trace:
  provenance (render_mask)  -- supervise generated spans, mask prompt/tools/observations/nudges
  B0 call curation          -- mask invalid-errored calls (kept in context); garbage quarantined
  B2 reasoning review       -- mask reasoning ords whose judge verdict != KEEP (UNCERTAIN->mask)

Output: sft_export/<trace>.json  with {trace, task, input_ids, labels, meta}
        labels = input_ids where supervised, else -100 (HF SFT convention).
        export_manifest.json  with counts/coverage/clusters/supervised-token dist/fixtures/B2.

Run after B2:   ./bin/python export_sft.py
Dry run now (no B2 file -> all reasoning KEEP):  ./bin/python export_sft.py --dry
"""
import argparse, json, hashlib
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import render_mask as R

FIX = json.loads((ROOT / 'render_fixtures.json').read_text())
SELJSON = json.loads((ROOT / 'stageb_selection.json').read_text())
SEL = SELJSON['selected_list']
V2 = {json.loads(l)['trace']: json.loads(l) for l in (ROOT / 'audit_manifest_v2.jsonl').open()}


def b2_mask_ords(trace, b2):
    if not b2:
        return frozenset()
    dec = b2.get('decisions', {}).get(trace, {})
    return frozenset(int(o) for o, d in dec.items() if d.get('verdict') != 'KEEP')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry', action='store_true', help='no B2 file: all reasoning KEEP (pipeline check)')
    a = ap.parse_args()
    b2 = json.loads((ROOT / 'b2_decisions.json').read_text()) if (ROOT / 'b2_decisions.json').is_file() else None
    if not a.dry and b2 is None:
        raise SystemExit('FAIL-CLOSED: no b2_decisions.json; a production export requires B2 verdicts.')
    outdir = ROOT / ('sft_export_dry' if a.dry else 'sft_export')  # --dry never writes into production
    outdir.mkdir(exist_ok=True)

    from collections import Counter, defaultdict
    fails = {'A1': 0, 'A2': 0, 'A4': 0, 'A5': 0, 'A6': 0, 'over_ctx': 0}
    sup_by_task = defaultdict(int); tok_by_task = defaultdict(int)
    lens = []; sup_total = 0; b2_masked = 0; final_tails_masked = 0
    staged = []            # written only if the WHOLE export passes (fail-closed)
    missing_b2 = []        # supervised reasoning spans lacking an explicit verdict
    for t in SEL:
        tr = json.loads((ROOT / 'kept_traces' / t).read_text())
        msgs, meta = R.trace_to_messages(tr)
        # supervised reasoning ords = reasoning-bearing assistant turns, minus truncated
        reasoning_ords, o = [], -1
        for m in msgs:
            if m.get('role') == 'assistant' and m.get('reasoning') and m.get('tool_calls'):
                o += 1
                if o not in meta['truncated_reasoning']:
                    reasoning_ords.append(o)
        dec = (b2 or {}).get('decisions', {}).get(t, {})
        if not a.dry:   # every supervised reasoning span must carry a B2 verdict (no default-KEEP)
            miss = [x for x in reasoning_ords if str(x) not in dec]
            if miss:
                missing_b2.append((t, miss))
        mords = b2_mask_ords(t, b2)
        b2_masked += len(mords)
        # final assistant text is a supervised target NOT reviewed by B2 -> mask it (fail-closed)
        r = R.render_and_mask(msgs, meta, mask_reasoning_ords=mords, supervise_final_text=False)
        r['_messages'] = msgs
        asrt = R.assertions(r, meta)
        ids, mask = r['ids'], r['mask']
        labels = [i if m else -100 for i, m in zip(ids, mask)]
        task = V2[t]['task']
        last = msgs[-1] if msgs else {}
        has_final = bool(last.get('role') == 'assistant' and (last.get('content') or '').strip() and not last.get('tool_calls'))
        final_tails_masked += 1 if has_final else 0
        rec = {'trace': t, 'task': task, 'input_ids': ids, 'labels': labels,
               'meta': {'rendered_tokens': len(ids), 'supervised_tokens': sum(mask),
                        'b2_masked_reasoning_ords': sorted(mords),
                        'reasoning_spans_reviewed': len(reasoning_ords),
                        'final_text_masked': has_final,
                        'invalid_calls_masked': meta['call_decisions'].count('invalid'),
                        'quarantined_at': meta['quarantined_at']}}
        staged.append((t[:-5] + '.json', rec))
        c, o5 = asrt['A5_calls_vs_obs']
        if asrt['A1_tool_response_tokens_supervised']: fails['A1'] += 1
        if asrt['A2_prefix_tokens_supervised']: fails['A2'] += 1
        if asrt['A4_leak_tool_response_marker'] or asrt['A4_leak_turn_system']: fails['A4'] += 1
        if c != o5: fails['A5'] += 1
        if asrt['A6_invalid_call_tokens_supervised']: fails['A6'] += 1
        if len(ids) > 32768: fails['over_ctx'] += 1
        lens.append(len(ids)); sup_total += sum(mask)
        sup_by_task[task] += sum(mask); tok_by_task[task] += len(ids)

    # FAIL-CLOSED gate: publish nothing on any coverage gap or assertion failure
    if missing_b2:
        raise SystemExit(f'FAIL-CLOSED: {len(missing_b2)} trace(s) have unreviewed supervised reasoning spans: {missing_b2[:5]}')
    if sum(fails.values()):
        raise SystemExit(f'FAIL-CLOSED: assertion failures on export, nothing published: {fails}')
    for fn, rec in staged:
        (outdir / fn).write_text(json.dumps(rec))

    lens.sort()
    def pc(p): return lens[min(len(lens) - 1, int(len(lens) * p))]
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]
    import transformers, google.adk
    manifest = {
        'dataset': 'sft_export (Stage-B strict pilot)', 'dry_run': a.dry,
        'traces': len(SEL), 'tasks': len(sup_by_task),
        'selected_by_task': SELJSON['selected_by_task'],
        'supervised_tokens_by_task': dict(sorted(sup_by_task.items(), key=lambda x: -x[1])),
        'rendered_tokens_total': sum(lens), 'supervised_tokens_total': sup_total,
        'rendered_tokens_p50': pc(.5), 'p90': pc(.9), 'max': lens[-1], 'over_32768': fails['over_ctx'],
        'b2_reasoning_spans_masked': b2_masked, 'b2_applied': bool(b2),
        'final_tails_masked': final_tails_masked,
        'final_text_policy': 'unreviewed final assistant text masked (not a B2 target in this pilot); '
                             'supervise only after a dedicated review pass',
        'export_dir': str(outdir.name),
        'assertion_fails_on_export': fails,
        'dedup_clusters': len(SELJSON['clusters']), 'reserve': SELJSON['reserve_count'],
        'source_review': {'reclaimed_FP': SELJSON['reclaimed_FP'],
                          'kept_out_source_dependent': SELJSON['kept_out_source_dependent']},
        'fixtures': {'template_sha256_16': sha(R.TOKDIR / 'chat_template.jinja'),
                     'tokenizer_json_sha256_16': sha(R.TOKDIR / 'tokenizer.json'),
                     'identity_suffix': FIX['identity_suffix'],
                     'tools': [x['function']['name'] for x in FIX['tools']],
                     'transformers': transformers.__version__, 'adk': google.adk.__version__},
        'OPEN_before_freeze': ['historical prompt-token mismatch (+169) UNRESOLVED; current '
                               'representation VERIFIED', 'serving-side token-array reconciliation '
                               'at pod-up', 'B2 judge run (31B) if dry_run'],
    }
    (ROOT / 'export_manifest.json').write_text(json.dumps(manifest, indent=1, default=str))
    print(f'=== EXPORT {"(DRY)" if a.dry else ""} {len(SEL)} traces -> {outdir.name}/ ===')
    print(f'assertion fails on export: {fails}  (all want 0)')
    print(f'rendered tokens p50={pc(.5)} p90={pc(.9)} max={lens[-1]}  over_32768={fails["over_ctx"]}')
    print(f'supervised tokens total={sup_total}  B2 reasoning spans masked={b2_masked} (applied={bool(b2)})')
    print(f'-> export_manifest.json')


if __name__ == '__main__':
    main()
