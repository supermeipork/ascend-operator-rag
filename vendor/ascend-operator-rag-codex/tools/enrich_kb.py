"""Build traceable operator knowledge from the supplied local materials.

Run from any directory with Python 3.11+. Zstandard archives use the zstd CLI.
Optional DOCX/PDF extraction uses python-docx and pypdf when installed.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import re
import subprocess
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

KB = Path(__file__).resolve().parent.parent
NATIONAL = KB.parent.parent
DATA = KB / 'data'
DATA.mkdir(exist_ok=True)
OPERATORS = {
    'ConcatD': r'ConcatD|concat_d',
    'ConfusionTransposeD': r'ConfusionTransposeD?|confusion_transpose_d',
    'CtcLossV2': r'CtcLossV2|ctc_loss_v2',
    'LayerNormV3': r'LayerNormV3|layer_norm_v3',
    'MultilabelMarginLoss': r'MultilabelMarginLoss|MultibelMarginLoss|Multible|multilabel_margin_loss',
    'PadV3Grad': r'PadV3Grad|PadV3GRrad|pad_v3_grad',
    'PReluGradUpdate': r'PReluGradUpdate|PReLuGrad|p_relu_grad_update',
    'QuantUpdateScatter': r'QuantUpdateScatter|quant_update_scatter',
    'StridedSliceGrad': r'StridedSliceGrad|strided_slice_grad',
    'SyncBatchNormGatherStats': r'SyncBatchNormGatherSta(?:ts|r)|sync_batch_norm_gather_stats',
}
OP_PATTERNS = {k: re.compile(v, re.I) for k, v in OPERATORS.items()}
DOMAIN = re.compile('|'.join(OPERATORS.values()) + r'|Ascend\s*C|AscendC|CANN|昇腾.{0,20}算子|华为.{0,20}算子|算子.{0,20}(?:开发|优化|报错|赛道)|DataCopyPad|msprof|TilingKey', re.I)
TECHNICAL = re.compile(r'kernel|tiling|host|910[bBcC]|DataCopy|TPipe|TQue|[a-z_]+\.cpp|aicore|error:|优化|精度|测评|评测|算子|编译', re.I)
ERROR_LINE = re.compile(r'(?:\.(?:cpp|cc|h|hpp):\d+(?::\d+)?:\s*(?:fatal\s+)?error:|undefined reference to|\berror:\s*(?:no matching|no member|use of undeclared|cannot convert|invalid|static assertion)|\b(?:EZ|E[EHZ])[0-9]{4,6}\b|\bACL_ERROR_[A-Z_]+\b|\b(?:AICore|AI Core|AICORE)\s*(?:Error|error|exception)|\bmismatched=\d+/\d+)', re.I)


def digest(value: str | bytes) -> str:
    return hashlib.sha256(value.encode('utf-8') if isinstance(value, str) else value).hexdigest()


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_jsonl(path: Path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')


def clean(text: str) -> str:
    text = text.replace('\r\n', '\n').replace('\r', '\n').replace('\x00', '')
    text = re.sub(r'-----BEGIN [^-]*PRIVATE KEY-----.*?-----END [^-]*PRIVATE KEY-----', '[已移除密钥]', text, flags=re.S)
    text = re.sub(r'\bsk-[a-zA-Z0-9_-]{20,}', '[已移除令牌]', text)
    text = re.sub(r'(https?://)[^\s/@:]+:[^\s/@]+@', r'\1[已移除凭据]@', text)
    text = re.sub(r'(?i)((?:password|passwd|api[_-]?key|access[_-]?token|secret|密码|口令)\s*[=:：]\s*)([\"\x27]?)[^\s,;\"\x27]{3,}\2', r'\1[已移除凭据]', text)
    text = re.sub(r'(?i)(sshpass\s+-p\s+)(?:\x27[^\x27]*\x27|\"[^\"]*\"|\S+)', r'\1[已移除凭据]', text)
    return text.strip()


def get_ops(text: str) -> list[str]:
    return [name for name, pattern in OP_PATTERNS.items() if pattern.search(text)]


def environment_mentions(text: str) -> dict:
    return {
        'hardware_mentions': sorted(set(re.findall(r'\b(?:Ascend\s*)?(?:910[Bb][1-4]?|910[Cc]|950|310[Pp]?[0-9]?)\b', text))),
        'cann_mentions': sorted(set(re.findall(r'CANN\s*(?:社区版|商用版)?\s*([6-9]\.[0-9]+(?:\.[0-9]+)?(?:\.[A-Za-z0-9]+)*)', text, re.I))),
    }


def clear_generated(folder: Path):
    """Remove files from this run's previously generated output folders only."""
    folder = folder.resolve()
    if folder.parent != (KB / 'corpus').resolve() or folder.name not in {'E-session-conversations', 'F-local-evidence'}:
        raise ValueError('unexpected generated directory')
    if folder.exists():
        for item in folder.rglob('*'):
            if item.is_file():
                item.unlink()
        for item in sorted(folder.rglob('*'), key=lambda p: len(p.parts), reverse=True):
            if item.is_dir():
                item.rmdir()
    folder.mkdir(parents=True, exist_ok=True)


def restore_base():
    archive = NATIONAL / 'ascend-operator-rag-codex.zip'
    records = []
    renames = []
    with zipfile.ZipFile(archive) as z:
        raw_contents = {}
        for info in z.infolist():
            if info.is_dir() or '__pycache__' in info.filename:
                continue
            name = info.filename
            if not info.flag_bits & 0x800:
                try:
                    name = name.encode('cp437').decode('utf-8')
                except (UnicodeError, LookupError):
                    pass
            rel = Path(*name.split('/')[1:])
            target = KB / rel
            if not target.resolve().is_relative_to(KB.resolve()):
                raise ValueError('unsafe archive path')
            content = z.read(info)
            raw_contents[digest(content)] = rel.as_posix()
            if rel.as_posix().startswith('corpus/') or rel.name.startswith(('README', 'INDEX')):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
            records.append({'file':rel.as_posix(),'sha256':digest(content),'bytes':len(content)})
        for file in KB.rglob('*'):
            if not file.is_file() or file.suffix == '.pyc' or any(p in {'data','E-session-conversations','F-local-evidence'} for p in file.parts):
                continue
            expected = raw_contents.get(digest(file.read_bytes()))
            if expected and file.relative_to(KB).as_posix() != expected:
                renames.append({'from':file.relative_to(KB).as_posix(),'to':expected})
                file.unlink()
    write_json(DATA / 'baseline-manifest.json', {'archive':str(archive),'archive_sha256':digest(archive.read_bytes()),'files':records,'repaired_filenames':renames})
    return records


def session_lines(file: Path):
    if file.suffix == '.zst':
        process = subprocess.Popen(['zstd','-dc','--',str(file)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8')
        yield from process.stdout
        error = process.stderr.read()
        if process.wait():
            raise OSError(error[:200])
    else:
        with file.open(encoding='utf-8-sig') as stream:
            yield from stream


def content_text(payload: dict) -> str:
    return '\n'.join(c['text'] for c in payload.get('content', []) if isinstance(c,dict) and isinstance(c.get('text'),str))


def request_text(text: str) -> str:
    text = text.strip()
    if not text or text.startswith(('<environment_context','<INSTRUCTIONS>','# AGENTS.md','<app-context','<permissions','<skills_','<collaboration','<subagent','<user_instructions')):
        return ''
    if text.startswith('<') and '# Files mentioned by the user:' not in text and '## My request' not in text:
        return ''
    return clean(text)


def is_handoff(text: str) -> bool:
    markers = re.findall(r'(?i)context summary|conversation summary|compaction|current task|next steps|next actions|user preferences|user request|previous work|current state|remaining work|current process|next turn|remote root|last actions|user constraints|下一步建议|用户偏好|上下文摘要|尚未完成事项|当前最新状态', text)
    english = len(re.findall(r'[A-Za-z]', text))
    chinese = len(re.findall(r'[\u4e00-\u9fff]', text))
    return bool(re.match(r'(?i)^\s*(?:you are (?:continuing|working)|conversation (?:summary|context)|context (?:summary|checkpoint))',text)) or (len(markers)>=2 and english>chinese*2) or len(markers)>=4


def build_sessions(root: Path):
    out = KB / 'corpus/E-session-conversations'
    clear_generated(out)
    stats = collections.Counter()
    months = collections.defaultdict(collections.Counter)
    manifests = []
    messages = []
    sources = []
    for file in sorted(root.rglob('*.jsonl*')):
        if file.suffix not in {'.zst','.jsonl'} or file.name.endswith('01a24ed7-297e-7531-b9d7-694f8182e1f7.jsonl'):
            if file.name.endswith('01a24ed7-297e-7531-b9d7-694f8182e1f7.jsonl'):
                stats['current_session_excluded'] += 1
            continue
        stats['scanned_files'] += 1
        month = '2026-' + file.relative_to(root).parts[0]
        months[month]['scanned_files'] += 1
        turns = []
        current = None
        seen_messages = set()
        session_id = re.findall(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}',file.name)[-1]
        try:
            for line_number, line in enumerate(session_lines(file),1):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    stats['invalid_json_lines'] += 1
                    continue
                payload = event.get('payload',{})
                if event.get('type') != 'response_item':
                    continue
                role = payload.get('role')
                if payload.get('type') == 'message' and role == 'user':
                    text = request_text(content_text(payload))
                    if not text:
                        continue
                    key = digest('user\n'+text)
                    if key in seen_messages:
                        continue
                    seen_messages.add(key)
                    current = {'user':text,'messages':[],'line':line_number,'timestamp':event.get('timestamp','')}
                    turns.append(current)
                elif current and payload.get('type') == 'message' and role == 'assistant' and payload.get('channel') in (None,'final','commentary'):
                    text = clean(content_text(payload))
                    if not text or is_handoff(text):
                        continue
                    key = digest('assistant\n'+text)
                    if key in seen_messages:
                        continue
                    seen_messages.add(key)
                    current['messages'].append({'role':'assistant','text':text,'archive_line':line_number,'timestamp':event.get('timestamp','')})
                elif current and payload.get('type') in {'function_call_output','custom_tool_call_output'}:
                    value = payload.get('output','')
                    if isinstance(value,list):
                        value = '\n'.join(str(v.get('text','')) for v in value if isinstance(v,dict))
                    if not isinstance(value,str):
                        continue
                    # Only literal compiler/runtime diagnostics are useful evidence here.
                    found = [clean(s.strip()) for s in value.replace('\\n','\n').splitlines() if len(s) < 1200 and ERROR_LINE.search(s) and 'ACL_ERROR_NONE' not in s]
                    for error in dict.fromkeys(found):
                        key = digest('diagnostic\n'+error)
                        if key not in seen_messages:
                            seen_messages.add(key)
                            current['messages'].append({'role':'diagnostic','text':error,'archive_line':line_number,'timestamp':event.get('timestamp','')})
        except Exception as exc:
            stats['read_failures'] += 1
            manifests.append({'archive':str(file),'status':'read_failed','error':type(exc).__name__})
            continue
        anchored = any(DOMAIN.search(t['user']) for t in turns)
        if not anchored:
            manifests.append({'archive':str(file),'status':'unrelated','month':month})
            continue
        relevant_turns = []
        active = False
        for turn in turns:
            direct = bool(DOMAIN.search(turn['user']))
            reply_text = '\n'.join(m['text'] for m in turn['messages'])
            followup = active and (bool(TECHNICAL.search(turn['user'])) or bool(DOMAIN.search(reply_text)))
            if direct or followup:
                active = True
                kept = [m for m in turn['messages'] if m['role']=='diagnostic' or DOMAIN.search(m['text']) or TECHNICAL.search(m['text']) or (len(m['text']) < 800 and any(c.isdigit() for c in m['text']))]
                if kept:
                    relevant_turns.append({**turn,'messages':kept})
        if not relevant_turns:
            manifests.append({'archive':str(file),'status':'no_technical_reply','month':month})
            continue
        all_text = '\n'.join(t['user']+'\n'+'\n'.join(m['text'] for m in t['messages']) for t in relevant_turns)
        ops = get_ops(all_text)
        rel = f'E-session-conversations/{month}/{session_id}.md'
        path = KB / 'corpus' / rel
        path.parent.mkdir(parents=True,exist_ok=True)
        title = '、'.join(ops) or 'Ascend C 与 CANN 开发'
        md = [f'# {title} 历史会话 {session_id}', '', '以下内容保留会话当时的陈述，验证范围以各段原文为准。性能引用须对照 G-case-library 的证据和测试条件。', '',f'归档文件 `{file}`', '', f'会话日期 {relevant_turns[0]["timestamp"]}', '']
        source_id = 'session-'+session_id
        for index, turn in enumerate(relevant_turns,1):
            md.extend([f'## 第 {index} 轮 {title}', '', f'### 用户问题 {turn["timestamp"]}', '',turn['user'],''])
            turn_messages = [{'role':'user','text':turn['user'],'archive_line':turn['line'],'timestamp':turn['timestamp']},*turn['messages']]
            for message in turn_messages:
                if message['role'] != 'user':
                    label = '编译或执行诊断摘录' if message['role']=='diagnostic' else '处理记录'
                    md.extend([f'### {label} {message["timestamp"]}', '',f'归档第 {message["archive_line"]} 行', '',message['text'],''])
                messages.append({'id':'msg-'+digest(f'{session_id}:{message["archive_line"]}:{message["text"]}')[:20],'source_id':source_id,'session_id':session_id,'archive':str(file),'archive_line':message['archive_line'],'turn_index':index,'role':message['role'],'timestamp':message['timestamp'],'operators':get_ops(message['text']) or ops,'verification_status':'conversation_report','text':message['text']})
        path.write_text('\n'.join(md),encoding='utf-8')
        sources.append({'source_id':source_id,'corpus_file':rel,'source_type':'conversation','source_path':str(file),'date':relevant_turns[0]['timestamp'][:10],'operators':ops,'verification_status':'conversation_report','text_sha256':digest(path.read_bytes()),**environment_mentions(all_text)})
        stats['relevant_sessions'] += 1
        stats['relevant_turns'] += len(relevant_turns)
        stats['diagnostics'] += sum(m['role']=='diagnostic' for t in relevant_turns for m in t['messages'])
        months[month]['relevant_sessions'] += 1
        manifests.append({'archive':str(file),'session_id':session_id,'status':'included','month':month,'turns':len(relevant_turns),'operators':ops,'corpus_file':rel})
    stats['messages'] = len(messages)
    write_jsonl(DATA / 'messages.jsonl',messages)
    write_jsonl(DATA / 'session-manifest.jsonl',manifests)
    summary = {'counts':dict(stats),'months':{m:dict(c) for m,c in sorted(months.items())}}
    write_json(DATA / 'session-summary.json',summary)
    return sources,summary


def decode_text(raw: bytes) -> str:
    for encoding in ('utf-8-sig','utf-16','gb18030'):
        try:
            return raw.decode(encoding)
        except UnicodeError:
            continue
    return raw.decode('utf-8',errors='replace')


def docx_text(file: Path) -> str:
    from docx import Document
    from docx.oxml.ns import qn
    doc = Document(file)
    sections = []
    for block in doc.element.body:
        if block.tag == qn('w:tbl'):
            rows = []
            for row in block.findall(qn('w:tr')):
                cells = []
                for cell in row.findall(qn('w:tc')):
                    cells.append(' '.join(t.text or '' for t in cell.iter() if t.tag in {qn('w:t'),qn('m:t')}))
                rows.append(' | '.join(cells))
            sections.append('\n'.join(rows))
        else:
            text = ''.join(t.text or '' for t in block.iter() if t.tag in {qn('w:t'),qn('m:t')})
            if text.strip():
                sections.append(text)
    return '\n\n'.join(sections)


def pdf_text(file: Path) -> str:
    from pypdf import PdfReader
    return '\n\n'.join(f'## PDF 第 {n} 页\n\n{page.extract_text() or "[本页没有可提取文字]"}' for n,page in enumerate(PdfReader(file).pages,1))


def acceptable_file(file: Path, archive_member=False) -> bool:
    name = file.name.lower()
    if name.startswith(('._','~$')) or any(p in {'.git','__MACOSX','__pycache__','CMakeFiles','node_modules'} for p in file.parts):
        return False
    suffix = file.suffix.lower()
    if suffix not in {'.md','.txt','.json','.log','.csv','.docx','.pdf'}:
        return False
    if re.search(r'^(?:cmakecache|cmakeoutput|cmakeerror|link|install_manifest|sha256sums|requirements|license)',name):
        return False
    if suffix == '.json' and re.search(r'all_version_sources|^(?:compile_commands|package-lock|tsconfig)',name):
        return False
    if suffix == '.csv' and re.search(r'api_statistic|task_time|step_trace|l2_cache|l2cache|memory_record',name):
        return False
    if suffix == '.txt' and (name == 'cmakelists.txt' or '网页' in str(file)):
        return False
    if suffix == '.md' and ('/tests/ut/common/' in file.as_posix() or name.endswith('skill.md') or name in {'agents.md','agents.project.md','agents.global-snippet.md'}):
        return False
    if archive_member and not re.search(r'readme|report|note|fix|summary|性能|优化|说明|实测|验证|日志|记录|comparison',str(file),re.I):
        return False
    return True


def build_local():
    out = KB / 'corpus/F-local-evidence'
    clear_generated(out)
    snapshots = out / 'snapshots'
    snapshots.mkdir()
    sources = []
    by_hash = {}
    scan = collections.Counter()
    excluded = []

    def add(source_path: str, raw: bytes, text: str, suffix: str):
        text = clean(text)
        if not text or len(text) < 40:
            scan['empty_or_short'] += 1
            return
        content_sha = digest(text)
        if content_sha in by_hash:
            by_hash[content_sha]['aliases'].append(source_path)
            scan['duplicates'] += 1
            return
        source_id = 'local-'+content_sha[:20]
        ops = get_ops(source_path+'\n'+text[:18000])
        group = ops[0] if len(ops)==1 else 'general'
        rel = f'F-local-evidence/snapshots/{group}/{content_sha[:20]}.md'
        target = KB / 'corpus' / rel
        target.parent.mkdir(parents=True,exist_ok=True)
        source_type = {'.log':'execution_log','.csv':'table','.json':'structured_result','.docx':'document_text','.pdf':'pdf_text'}.get(suffix,'local_report')
        title = Path(source_path.split('!/')[-1]).name
        md = f'# {"、".join(ops) or "昇腾算子开发"} {title}\n\n原始位置 `{source_path}`\n\n证据编号 `{source_id}`\n\n## 原始内容\n\n{text}\n'
        target.write_text(md,encoding='utf-8')
        dates = re.findall(r'2026[-_]?(?:0[5-9]|1[0-2])[-_]?[0-3][0-9]',source_path)
        record = {'source_id':source_id,'corpus_file':rel,'source_type':source_type,'source_path':source_path,'aliases':[],'original_sha256':digest(raw),'text_sha256':content_sha,'bytes':len(raw),'characters':len(text),'operators':ops,'date':dates[-1] if dates else '', 'verification_status':'local_record','extraction': '正文与表格的文本提取，公式保留文本顺序' if suffix=='.docx' else '逐页文字提取' if suffix=='.pdf' else '全文',**environment_mentions(text)}
        sources.append(record)
        by_hash[content_sha]=record
        scan['included_unique'] += 1
        scan['type_'+source_type] += 1

    roots = [NATIONAL / p for p in ('赛题','调优','练习题','影分身')]
    for root in roots:
        for file in sorted(root.rglob('*')):
            if not file.is_file() or not acceptable_file(file):
                continue
            scan['candidates'] += 1
            rel = file.relative_to(NATIONAL).as_posix()
            if file.stat().st_size > 4_000_000:
                scan['large_files_indexed_only'] += 1
                excluded.append({'source_path':rel,'reason':'large_trace_or_result','bytes':file.stat().st_size})
                continue
            try:
                raw = file.read_bytes()
                text = docx_text(file) if file.suffix.lower()=='.docx' else pdf_text(file) if file.suffix.lower()=='.pdf' else decode_text(raw)
                add(rel,raw,text,file.suffix.lower())
            except Exception as exc:
                scan['extraction_failures'] += 1
                excluded.append({'source_path':rel,'reason':type(exc).__name__})
    for file in NATIONAL.glob('*.pdf'):
        try:
            add(file.name,file.read_bytes(),pdf_text(file),'.pdf')
        except Exception as exc:
            excluded.append({'source_path':file.name,'reason':type(exc).__name__})
    # Archived reports can contain versions that have never been expanded locally.
    archives = sorted(p for root in roots for p in root.rglob('*.zip')) + [p for p in NATIONAL.glob('*.zip') if 'rag' not in p.name.lower()]
    for archive in archives:
        if '__MACOSX' in archive.parts:
            continue
        scan['archives_scanned'] += 1
        try:
            with zipfile.ZipFile(archive) as z:
                for info in z.infolist():
                    if info.is_dir() or info.file_size > 2_000_000 or not acceptable_file(Path(info.filename),True):
                        continue
                    raw = z.read(info)
                    if Path(info.filename).suffix.lower() in {'.pdf','.docx'}:
                        continue
                    member = info.filename
                    if not info.flag_bits & 0x800:
                        try:
                            member=member.encode('cp437').decode('utf-8')
                        except UnicodeError:
                            pass
                    add(archive.relative_to(NATIONAL).as_posix()+'!/'+member,raw,decode_text(raw),Path(member).suffix.lower())
        except (zipfile.BadZipFile,OSError,RuntimeError) as exc:
            scan['archive_failures'] += 1
            excluded.append({'source_path':archive.relative_to(NATIONAL).as_posix(),'reason':type(exc).__name__})
    # Read RAR packages with the bundled libarchive-backed tar executable. Some
    # filenames in old Chinese RAR headers are undecodable on Windows, but their
    # text payloads are still useful and are deduplicated against expanded files.
    rar_archives = list(NATIONAL.glob('*.rar'))
    for root in roots:
        rar_archives.extend(root.rglob('*.rar'))
    for archive in sorted(set(rar_archives)):
        scan['archives_scanned'] += 1
        try:
            with tempfile.TemporaryDirectory(prefix='ascend_rar_') as temp_dir:
                result = subprocess.run(['tar','-xf',str(archive),'-C',temp_dir], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
                if result.returncode:
                    scan['rar_partial_extractions'] += 1
                    excluded.append({'source_path':archive.relative_to(NATIONAL).as_posix(),'reason':'partial_rar_extraction'})
                for file in sorted(Path(temp_dir).rglob('*')):
                    if not file.is_file() or not acceptable_file(file):
                        continue
                    try:
                        raw=file.read_bytes()
                        rel_member=file.relative_to(temp_dir).as_posix()
                        suffix = file.suffix.lower()
                        text = docx_text(file) if suffix == '.docx' else pdf_text(file) if suffix == '.pdf' else decode_text(raw)
                        add(archive.relative_to(NATIONAL).as_posix()+'!/'+rel_member,raw,text,suffix)
                    except Exception as exc:
                        scan['extraction_failures'] += 1
                        excluded.append({'source_path':archive.relative_to(NATIONAL).as_posix()+'!/'+file.relative_to(temp_dir).as_posix(),'reason':type(exc).__name__})
        except (OSError, subprocess.SubprocessError) as exc:
            scan['archive_failures'] += 1
            excluded.append({'source_path':archive.relative_to(NATIONAL).as_posix(),'reason':type(exc).__name__})
    write_jsonl(DATA / 'local-manifest.jsonl',sources)
    write_json(DATA / 'local-exclusions.json',excluded)
    summary = {'counts':dict(scan),'indexed_only_or_excluded':len(excluded)}
    write_json(DATA / 'local-summary.json',summary)
    return sources,summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sessions',type=Path,default=Path(r'C:\Users\21914\.codex\sessions\2026'))
    ap.add_argument('--stage',choices=['all','base','sessions','local'],default='all')
    args=ap.parse_args()
    if args.stage in {'all','base'}:
        records=restore_base()
        print(json.dumps({'baseline_files':len(records)},ensure_ascii=False),flush=True)
    if args.stage in {'all','sessions'}:
        session_sources,summary=build_sessions(args.sessions)
        write_jsonl(DATA / 'session-sources.jsonl',session_sources)
        print(json.dumps({'sessions':summary},ensure_ascii=False),flush=True)
    if args.stage in {'all','local'}:
        local_sources,summary=build_local()
        print(json.dumps({'local':summary},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
