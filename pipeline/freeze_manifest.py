"""Freeze inventory: full SHA256 of the final export + every artifact and script that defines
it, so the pilot is reproducible and tamper-evident. Writes freeze_manifest_v2.json."""
import hashlib, json, glob
from pathlib import Path
ROOT = Path(__file__).resolve().parent
TOK = ROOT.parent.parent / 'type1_dataset/assets/tokenizers/gemma-4-31b-it-qat-w4a16-ct-v2'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


groups = {
    'export': sorted(glob.glob(str(ROOT / 'sft_export' / '*.json'))),
    'artifacts': [ROOT / f for f in ['render_fixtures.json', 'b2_decisions.json', 'b2_decisions_v1.json',
                  'stageb_selection.json', 'export_manifest.json', 'audit_manifest_v2.jsonl',
                  'audit_summary_v2.json', 'render_manifest.jsonl', 'MANIFEST.json', 'clean_report.json']],
    'scripts': [ROOT / f for f in ['audit_traces_v2.py', 'render_mask.py', 'selection_stageb.py',
                'b2_language_judge.py', 'export_sft.py', 'freeze_manifest.py', 'clean_traces.py']],
    'config': [ROOT / 'submission_config/agent.yaml', ROOT / 'submission_config/prompts/system.md',
               ROOT / 'submission_config/eval_config.yaml'],
    'tokenizer': [TOK / 'chat_template.jinja', TOK / 'tokenizer.json', TOK / 'tokenizer_config.json'],
}
inv = {}
total_bytes = 0
for g, paths in groups.items():
    inv[g] = {}
    for p in paths:
        p = Path(p)
        if not p.is_file():
            inv[g][p.name] = 'MISSING'
            continue
        b = p.stat().st_size
        inv[g][str(p.relative_to(ROOT)) if ROOT in p.parents else p.name] = {'sha256': sha(p), 'bytes': b}
        total_bytes += b
exp = [json.loads(Path(f).read_text()) for f in groups['export']]
sup = sum(sum(1 for x in e['labels'] if x != -100) for e in exp)
out = {
    'frozen': 'Stage-B strict SFT pilot',
    'export_files': len(groups['export']),
    'supervised_tokens_total': sup,
    'total_files_hashed': sum(len(v) for v in inv.values()),
    'total_bytes': total_bytes,
    'coverage_note': 'every supervised span has an explicit eligibility decision: reasoning=B2 verdict, '
                     'valid tool_call=B0 schema-valid, invalid call=masked, final assistant text=masked '
                     '(unreviewed in this pilot), observations/prompt/tools/nudges=masked.',
    'inventory': inv,
}
(ROOT / 'freeze_manifest_v2.json').write_text(json.dumps(out, indent=1))
print(f'frozen {len(groups["export"])} export files; {out["total_files_hashed"]} files hashed; '
      f'supervised_tokens={sup}; {total_bytes} bytes')
print('-> freeze_manifest_v2.json')
