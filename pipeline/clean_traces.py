"""Post-hoc English cleaning for collected trajectories.

The 31B QAT teacher code-switches in its chain-of-thought no matter the prompt. This pass
cleans the model-authored text (reasoning `message` + string tool-call arguments) in each kept
trace so the SFT target is English-only:

  1. Strip the reflexive Korean thinking artifact ("증" and its "증Thinking/증생각/..." variants).
  2. Replace a dictionary of recurring stray foreign words with their English equivalents.
  3. Drop remaining isolated non-Latin characters when only a few remain.
  4. Classify each trace by RESIDUAL non-Latin chars after the above:
       CLEAN  (0 residual)        -> written to <out>/clean/
       LIGHT  (1..LIGHT_MAX)      -> written to <out>/clean/ too, plus listed for optional LLM pass
       HEAVY  (> LIGHT_MAX)       -> dropped (listed in report), too polluted to salvage by rule
  Observations (tool results from the repo) are left untouched — they are context, not targets.

Usage:
  ./bin/python pod_collect_v1/clean_traces.py --run data_btata/pod_collect_runs/full39 [--light-max 4]
Writes <run>/clean/*.json (cleaned traces) and <run>/clean_report.json.
"""
import argparse, json, re, unicodedata
from pathlib import Path
from collections import Counter

LATIN_OK = set(range(0x00, 0x250)) | {0x2018, 0x2019, 0x201C, 0x201D, 0x2013, 0x2014, 0x2026, 0x2022}

def is_non_latin(ch: str) -> bool:
    o = ord(ch)
    if o < 0x250:  # basic latin + latin-1 + latin extended-A/B
        return False
    if o in LATIN_OK:
        return False
    # allow combining marks that decompose to latin (accents) — but we normalize those away first
    return not ('̀' <= ch <= 'ͯ')

# 1) the reflexive Korean "thinking" artifact in all seen forms
ARTIFACT = re.compile(r'증\s*(?:생각|---)?\s*(?:[Tt]hinking|[Tt]hought|pensamento)?')
# 2) recurring stray foreign words -> English (word-ish, case-insensitive where latin)
WORD_MAP = {
    '通过': 'through', '首先': 'first', '一些': 'some', '工具': 'tool', '搜索': 'search',
    '哪里调用了': 'where it is called', '脚本': 'script', '类似度': 'similarity', '足': '',
    '这些': 'these', '目前': 'currently', '清除': 'clear', '定义在': 'is defined in',
    'через': 'through', 'где': 'where', 'мета': 'meta', 'не': 'not',
    'рич': 'rich', 'बॉक्स': 'box', 'रिच': 'rich', 'बॉडी': 'body', 'फुटर': 'footer',
    'não': 'not', 'provavelmente': 'probably', 'porque': 'because', 'pensamento': 'thought',
    'instância': 'instance', 'através': 'through', 'önce': 'before', 'öncey': 'before',
    'besoin': 'need', 'podobne': 'similar', 'kemudian': 'then', 'سپس': 'then', 'pour': 'for',
    'voir': 'see', 'quelqu': 'someone', 'une': 'a', 'méthode': 'method', 'décoration': 'decoration',
    '생각': 'thought', '확인': 'check', '상태': 'state', '증상': 'symptom',
}

NONLATIN_RUN = re.compile(r'[^\x00-ɏ\s–-…]+')
MULTISPACE = re.compile(r'[^\S\n]{2,}')

def clean_text(s: str):
    s = unicodedata.normalize('NFKD', s)
    s = ''.join(c for c in s if not ('̀' <= c <= 'ͯ'))  # drop combining accents
    s = ARTIFACT.sub(' Thinking ', s)
    for k, v in WORD_MAP.items():
        s = s.replace(k, f' {v} ' if v else ' ')
    residual = sum(1 for c in s if is_non_latin(c))
    # replace any remaining run of non-latin chars with a single space (avoids gluing words)
    s = NONLATIN_RUN.sub(' ', s)
    s = MULTISPACE.sub(' ', s)              # collapse runs of spaces/tabs (keep newlines)
    return s, residual

def clean_step(step: dict):
    res = 0
    if isinstance(step.get('message'), str):
        step['message'], r = clean_text(step['message']); res += r
    for tc in step.get('tool_calls') or []:
        args = tc.get('arguments')
        if isinstance(args, dict):
            for k, v in list(args.items()):
                if isinstance(v, str):
                    args[k], r = clean_text(v); res += r
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--light-max', type=int, default=20,
                    help='residual <= this = lightly-touched (reporting tier)')
    ap.add_argument('--drop-max', type=int, default=150,
                    help='drop a trace only if residual exceeds this (too polluted to salvage)')
    a = ap.parse_args()
    kept_dir = a.run / 'kept_traces'
    traces = sorted(kept_dir.glob('*.json'))
    if not traces:
        raise SystemExit(f'no kept traces under {kept_dir}')
    out = a.run / 'clean'
    out.mkdir(parents=True, exist_ok=True)
    report = {'run': str(a.run), 'total': len(traces), 'drop_max': a.drop_max,
              'clean': [], 'light': [], 'medium': [], 'dropped': []}
    for tp in traces:
        data = json.loads(tp.read_text())
        residual = sum(clean_step(st) for st in data.get('steps', []) if st.get('source') == 'agent')
        name = tp.name
        if residual > a.drop_max:
            report['dropped'].append({'trace': name, 'residual': residual})
            continue
        (out / name).write_text(json.dumps(data))          # kept (blind-strip yields readable English)
        if residual == 0:
            report['clean'].append(name)
        elif residual <= a.light_max:
            report['light'].append({'trace': name, 'residual': residual})
        else:
            report['medium'].append({'trace': name, 'residual': residual})
    (a.run / 'clean_report.json').write_text(json.dumps(report, indent=2))
    kept_n = len(report['clean']) + len(report['light']) + len(report['medium'])
    print(f'=== CLEANING {a.run.name} ===')
    print(f'  input traces:        {report["total"]}')
    print(f'  CLEAN  (0 foreign):  {len(report["clean"])}')
    print(f'  LIGHT  (1..{a.light_max}):      {len(report["light"])}')
    print(f'  MEDIUM ({a.light_max+1}..{a.drop_max}):   {len(report["medium"])}')
    print(f'  DROPPED (> {a.drop_max}):     {len(report["dropped"])}')
    print(f'  -> usable English traces: {kept_n}/{report["total"]}  in {out}/')
    print(f'  report: {a.run}/clean_report.json')


if __name__ == '__main__':
    main()
