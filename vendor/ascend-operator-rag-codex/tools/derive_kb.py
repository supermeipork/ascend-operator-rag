"""Derive case cards, a performance ledger and provenance for the RAG package."""
import csv
import io
import json
import math
import re
from collections import Counter
from pathlib import Path

from enrich_kb import KB, NATIONAL, DATA, digest, get_ops, write_json, write_jsonl


def read_jsonl(file):
    return [json.loads(line) for line in file.read_text(encoding='utf-8').splitlines() if line.strip()]


def snapshot_text(source):
    return (KB/'corpus'/source['corpus_file']).read_text(encoding='utf-8').split('## 原始内容\n\n',1)[-1].rstrip()


def build():
    local=read_jsonl(DATA/'local-manifest.jsonl')
    sessions=read_jsonl(DATA/'session-sources.jsonl')
    baseline=json.loads((DATA/'baseline-manifest.json').read_text(encoding='utf-8'))
    sources=[]
    for item in baseline['files']:
        if not item['file'].startswith('corpus/'):
            continue
        rel=item['file'][len('corpus/'):]
        file=KB/'corpus'/rel
        text=file.read_text(encoding='utf-8')
        urls=list(dict.fromkeys(re.findall(r'https?://[^\s)<>\]`]+',text)))
        sources.append({'source_id':'base-'+digest(rel)[:20],'corpus_file':rel,'source_type':'baseline_document','source_path':baseline['archive']+'!/'+item['file'],'original_sha256':item['sha256'],'operators':get_ops(rel+'\n'+text[:2000]),'verification_status':'baseline_claims_retained','urls':urls})
    sources.extend(local)
    sources.extend(sessions)
    by_path={s['corpus_file']:s for s in sources}
    for source in local:
        for alias in [source['source_path'],*source['aliases']]:
            by_path[alias]=source

    benchmarks=[]
    summaries=[]
    perf_corpus=KB/'corpus/G-case-library'
    perf_corpus.mkdir(exist_ok=True)
    for f in perf_corpus.glob('*.md'):
        f.unlink()

    def add_metric(source,operator,experiment,case,base,final,version,**extra):
        if not base or not final or base<=0 or final<=0:
            return
        speedup=base/final
        benchmarks.append({'id':'bench-'+digest(f'{source["source_id"]}/{experiment}/{case}/{version}')[:20], 'source_id':source['source_id'],'operator':operator,'experiment':experiment,'case':str(case),'baseline_version':'baseline','candidate_version':version,'baseline_us':base,'candidate_us':final,'speedup':speedup,'latency_reduction_pct':(1-final/base)*100,'throughput_gain_pct':(speedup-1)*100,'metric_scope':'historical_device_record','verification_status':'recomputed_from_local_record',**extra})

    strided_logs = {}
    for source in local:
        match = re.search(r'优化记录_20261111/logs/test_(\w+).log$', source['source_path'])
        if match:
            report = re.search(r'VERIFY (\d+) cases; failures: \[(.*?)\]', snapshot_text(source))
            if report:
                strided_logs[match[1]] = ('failed' if report[2].strip() else 'passed', source['source_id'])

    for source in local:
        name=source['source_path']
        if 'CTCLossV2_comparison_20261111.json' in name:
            obj=json.loads(snapshot_text(source))
            base={str(r['case']):r for r in obj['baseline']['timings']}
            for version,data in obj.items():
                if version=='baseline' or not isinstance(data,dict) or 'timings' not in data:
                    continue
                for row in data['timings']:
                    case=str(row['case'])
                    if case in base:
                        add_metric(source,'CtcLossV2','ctc-20261111',case,base[case]['median_us'],row['median_us'],version,aggregation='median_per_case_as_recorded',baseline_min_us=base[case]['min_us'],baseline_max_us=base[case]['max_us'],candidate_min_us=row['min_us'],candidate_max_us=row['max_us'],reported_passed=data.get('passed'),shape=None)
        if source['source_type']!='table':
            continue
        if 'performance' not in name.lower() and not name.endswith('repeated_results.csv'):
            continue
        rows=list(csv.DictReader(io.StringIO(snapshot_text(source))))
        if not rows:
            continue
        operator='MultilabelMarginLoss' if 'Multibel' in name else 'StridedSliceGrad' if 'StridedSliceGrad' in name else None
        if not operator:
            continue
        experiment=name.rsplit('/',1)[0]+'/'+Path(name).stem
        for row in rows:
            if {'baseline_us','final_us'}<=row.keys():
                add_metric(source,operator,experiment,row['case'],float(row['baseline_us']),float(row['final_us']),'final',aggregation='paired_values_as_recorded',shape=None)
            elif {'baseline_us','optimized_us'}<=row.keys():
                add_metric(source,operator,experiment,row['case'],float(row['baseline_us']),float(row['optimized_us']),'optimized',aggregation='paired_values_as_recorded',shape=None)
            elif {'baseline_median_us','final_median_us'}<=row.keys():
                add_metric(source,operator,experiment,row['case'],float(row['baseline_median_us']),float(row['final_median_us']),'final',aggregation='median_as_recorded',shape=None)
            elif 'baseline' in row:
                for version in sorted(row.keys()-{'case','shape','dy','dtype','baseline'}):
                    if row[version]:
                        correctness, log_id = strided_logs.get(version, ('unknown', None))
                        add_metric(source,operator,experiment,row['case'],float(row['baseline']),float(row[version]),version,shape=row.get('shape'),dy_shape=row.get('dy'),dtype=row.get('dtype'),aggregation='source_table_values', suite_correctness=correctness, correctness_source_id=log_id)

    grouped={}
    for row in benchmarks:
        grouped.setdefault((row['source_id'],row['candidate_version']),[]).append(row)
    for (source_id,version),rows in grouped.items():
        ratios=[r['speedup'] for r in rows]
        gm=math.exp(sum(math.log(v) for v in ratios)/len(ratios))
        summaries.append({'source_id':source_id,'operator':rows[0]['operator'],'experiment':rows[0]['experiment'],'version':version,'case_count':len(rows),'geomean_speedup':gm,'equivalent_latency_reduction_pct':(1-1/gm)*100,'regressions_speedup_below_0_9':sum(v<0.9 for v in ratios),'regressions_latency_above_10pct':sum(r['candidate_us']>r['baseline_us']*1.1 for r in rows),'best_case':max(rows,key=lambda r:r['speedup'])['case'],'best_speedup':max(ratios),'worst_case':min(rows,key=lambda r:r['speedup'])['case'],'worst_speedup':min(ratios),'suite_correctness':rows[0].get('suite_correctness','passed' if rows[0].get('reported_passed') is True else 'unknown'),'correctness_source_id':rows[0].get('correctness_source_id')})
    write_jsonl(DATA/'benchmarks.jsonl',benchmarks)
    write_json(DATA/'benchmark-summary.json',summaries)

    cards=json.loads((DATA/'curated-cases.json').read_text(encoding='utf-8'))
    for card in cards:
        evidence=[]
        for ref in card.get('refs',[]):
            if ref not in by_path:
                raise ValueError(f'missing evidence for {card["id"]}: {ref}')
            evidence.append(by_path[ref])
        for session_id in card.get('sessions',[]):
            matching=[s for s in sessions if s['source_id']=='session-'+session_id]
            if not matching:
                raise ValueError('missing session '+session_id)
            evidence.extend(matching)
        card['evidence_source_ids']=list(dict.fromkeys(s['source_id'] for s in evidence))
        card['corpus_file']=f'G-case-library/{card["id"]}.md'
        md=[f'# {card["operator"]} {card["id"]} {card["title"]}','','## 问题与报错','',card['symptom'],'','## 原因','',card['cause'],'','## 解决方法','',card['solution'],'','## 验证范围','',card['validation'],'',f'证据状态 `{card["status"]}`','','## 性能结果','',card['performance'],'','## 来源','']
        for s in evidence:
            relative='../'+s['corpus_file']
            md.extend([f'- [{s["source_id"]}]({relative})',f'  原始位置 `{s["source_path"]}`'])
        (KB/'corpus'/card['corpus_file']).write_text('\n'.join(md)+'\n',encoding='utf-8')
        sources.append({'source_id':'case-'+card['id'],'corpus_file':card['corpus_file'],'source_type':'curated_case','source_path':'data/curated-cases.json','operators':[] if card['operator']=='General' else [card['operator']],'verification_status':card['status'],'evidence_source_ids':card['evidence_source_ids']})
    write_jsonl(DATA/'cases.jsonl',cards)

    md=['# 历史实测性能账本','','速度比为 baseline_us / candidate_us。延迟降低为 (1-candidate_us/baseline_us)×100。几何平均按每组共同用例计算。正确性字段为 failed 的版本只用于复盘。unknown 表示账本未关联明确的正确性结果。文件名含 tbest 的 2026-11-09 MultilabelMarginLoss CSV 是本地 baseline/final 对比，平台排名证据以提交记录为准。','','## 逐组汇总','','| 算子 | 实验与版本 | 场景数 | 几何平均速度比 | 速度比低于0.9的数量 | 正确性 |','|---|---|---:|---:|---:|---|']
    for row in summaries:
        md.append(f'| {row["operator"]} | {row["experiment"]} / {row["version"]} | {row["case_count"]} | {row["geomean_speedup"]:.6f}x | {row["regressions_speedup_below_0_9"]} | {row["suite_correctness"]} |')
    for (sid,version),rows in grouped.items():
        source=next(s for s in local if s['source_id']==sid)
        md.extend(['',f'## {rows[0]["operator"]} {rows[0]["experiment"]} {version}','',f'来源 [{sid}](../{source["corpus_file"]})','','| 用例 | 基线 us | 候选 us | 速度比 | 延迟降低 % |','|---|---:|---:|---:|---:|'])
        for row in rows:
            md.append(f'| {row["case"]} | {row["baseline_us"]:.4f} | {row["candidate_us"]:.4f} | {row["speedup"]:.6f} | {row["latency_reduction_pct"]:.3f} |')
    path=perf_corpus/'performance-ledger.md'
    path.write_text('\n'.join(md)+'\n',encoding='utf-8')
    sources.append({'source_id':'derived-performance','corpus_file':path.relative_to(KB/'corpus').as_posix(),'source_type':'derived_performance','source_path':'data/benchmarks.jsonl','operators':['CtcLossV2','MultilabelMarginLoss','StridedSliceGrad'],'verification_status':'recomputed_from_local_record','evidence_source_ids':list(dict.fromkeys(r['source_id'] for r in benchmarks))})

    messages=read_jsonl(DATA/'messages.jsonl')
    errors={}
    for message in messages:
        if message['role']!='diagnostic':
            continue
        normalized=re.sub(r':\d+(?::\d+)?:',':<line>:',message['text'])
        key=digest(normalized)[:16]
        if key not in errors:
            errors[key]={'id':'error-'+key,'signature':message['text'],'operators':message['operators'],'occurrences':[],'status':'diagnostic_excerpt_solution_must_be_checked_in_context'}
        errors[key]['occurrences'].append({k:message[k] for k in ('source_id','archive_line','turn_index','timestamp')})
    write_jsonl(DATA/'error-signatures.jsonl',errors.values())
    error_doc=['# 历史报错签名索引','','编译器与执行诊断按签名归并。具体解决过程见同一会话轮次，人工核对的案例见 G-case-library。','','## 诊断签名','']
    for item in errors.values():
        error_doc.extend([f'### {item["id"]} {"、".join(item["operators"]) or "通用开发"}','','```text',item['signature'],'```',''])
        for occurrence in item['occurrences']:
            source=next(s for s in sessions if s['source_id']==occurrence['source_id'])
            error_doc.append(f'- [{source["source_id"]} 第 {occurrence["turn_index"]} 轮，第 {occurrence["archive_line"]} 行](../{source["corpus_file"]})')
        error_doc.append('')
    path=perf_corpus/'error-signatures.md'
    path.write_text('\n'.join(error_doc),encoding='utf-8')
    sources.append({'source_id':'derived-errors','corpus_file':path.relative_to(KB/'corpus').as_posix(),'source_type':'error_index','source_path':'data/error-signatures.jsonl','operators':[],'verification_status':'diagnostic_excerpt'})

    for source in sources:
        file=KB/'corpus'/source['corpus_file']
        source['snapshot_sha256']=digest(file.read_bytes())
        source['snapshot_characters']=len(file.read_text(encoding='utf-8'))
    write_jsonl(DATA/'sources.jsonl',sources)
    write_json(DATA/'enrichment-summary.json',{'baseline_documents':sum(s['source_type']=='baseline_document' for s in sources),'conversation_documents':len(sessions),'local_documents':len(local),'curated_cases':len(cards),'performance_pairs':len(benchmarks),'performance_groups':len(summaries),'error_signatures':len(errors),'corpus_documents':len(sources)})
    print(json.dumps(json.loads((DATA/'enrichment-summary.json').read_text(encoding='utf-8')),ensure_ascii=False))


if __name__=='__main__':
    build()
