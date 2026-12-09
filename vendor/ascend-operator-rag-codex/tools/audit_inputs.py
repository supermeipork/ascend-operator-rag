import collections
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(r'C:\Users\21914\.codex\sessions\2026')
DOMAIN = re.compile(r'ConcatD|ConfusionTranspose|CtcLoss|CTCLoss|LayerNormV3|MultilabelMargin|MultibelMargin|PadV3Grad|PReluGrad|QuantUpdate|StridedSliceGrad|SyncBatchNorm|Ascend\s*C|AscendC|CANN|昇腾.*算子|华为.*算子|算子.*(?:开发|优化|报错|赛道)|DataCopyPad|SetFlag|msprof', re.I)

def lines(p):
    if p.suffix == '.zst':
        process = subprocess.Popen(['zstd', '-dc', '--', str(p)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding='utf-8')
        yield from process.stdout
        if process.wait():
            raise ValueError('decompression failed')
    else:
        with p.open(encoding='utf-8') as f:
            yield from f

def main():
    counters = collections.Counter()
    candidates = []
    for file in sorted(ROOT.rglob('*.jsonl*')):
        users = []
        event_users = 0
        public_assistants = 0
        try:
            for line in lines(file):
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    counters['invalid_json_lines'] += 1
                    continue
                p = o.get('payload', {})
                if o.get('type') == 'response_item' and p.get('type') == 'message' and p.get('role') == 'user':
                    text = '\n'.join(c.get('text','') for c in p.get('content',[]) if isinstance(c,dict) and isinstance(c.get('text'),str))
                    if not text.strip() or text.lstrip().startswith(('<environment_context>','<INSTRUCTIONS>','# AGENTS.md','<app-context>','<permissions','<skills_','<collaboration','<subagent','<user_instructions>')):
                        continue
                    event_users += 1
                    if DOMAIN.search(text):
                        users.append(text)
                if o.get('type') == 'response_item' and p.get('type') == 'message' and p.get('role') == 'assistant' and p.get('channel') in (None, 'final', 'commentary'):
                    public_assistants += 1
            counters['files'] += 1
            counters['user_messages'] += event_users
            counters['public_responses'] += public_assistants
            if users:
                candidates.append({'file':str(file.relative_to(ROOT)), 'matched_user_requests':len(users),'sample':re.sub(r'\s+',' ',users[0])[-450:]})
        except Exception as e:
            counters['read_errors'] += 1
    print(json.dumps({'counts':counters,'candidate_sessions':len(candidates),'nov_dec': [c for c in candidates if c['file'].startswith(('11','12'))]},ensure_ascii=False,indent=2))
    z = Path(r'D:\IDM\Compressed\ICT\ICT大赛算子赛道\国赛\ascend-operator-rag-codex.zip')
    with zipfile.ZipFile(z) as f:
        print(json.dumps({'zip_names':[(i.filename,i.flag_bits) for i in f.infolist() if i.filename.count('/') < 2]},ensure_ascii=False))

if __name__ == '__main__':
    main()
