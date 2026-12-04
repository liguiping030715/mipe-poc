"""Freeze and replay the P11 semantic regression suite; no training or app changes."""
import argparse
import hashlib
import json
import platform
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

ROOT = Path('evaluation/p13_v1')
FREEZE = ROOT / 'freeze.json'
DEV = Path('evidence/p11_semantic_dev/manifest.json')
HOLD = Path('evidence/p11_holdout/manifest.json')
P05 = Path('results/p11_05_semantic_test.json')
P06 = Path('results/p11_06_rag_semantic_test.json')
P08 = Path('results/p11_08_holdout_test.json')
BASE_MODELS = {'M0': Path('models/base/Qwen3-0.6B'), 'M3': Path('models/merged/M3')}


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_new(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def require(test, message):
    if not test:
        raise RuntimeError(message)


def fingerprint(paths):
    result = {}
    for path in sorted(set(map(Path, paths))):
        require(path.is_file(), f'Missing asset: {path}')
        result[str(path)] = digest(path)
    return result


def tree(path):
    path = Path(path)
    require(path.is_dir(), f'Missing directory: {path}')
    files = [p for p in path.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    require(bool(files), f'Empty directory: {path}')
    return files


def model_hash(path):
    path = Path(path)
    files = tree(path)
    require(any(p.suffix in ('.safetensors', '.bin') for p in files), 'Model weights missing')
    return {str(p.relative_to(path)): digest(p) for p in sorted(files)}


def env_info():
    libs = {}
    for name in ('torch', 'transformers', 'tokenizers', 'accelerate', 'python-docx'):
        try:
            libs[name] = version(name)
        except PackageNotFoundError:
            libs[name] = None
    return {'python': sys.version, 'platform': platform.platform(), 'packages': libs}


def index(rows, key):
    out = {row[key]: row for row in rows}
    require(len(out) == len(rows), f'Duplicate {key}')
    return out


def historical_output(row, method):
    x = row.get(method + '_output', row.get(method))
    require(isinstance(x, dict), f'Missing historical record: {method}')
    require('candidates' in x and 'raw_output' in x, f'Missing historical output: {method}')
    return x


def freeze(ui_dir):
    require(not FREEZE.exists(), 'Freeze already exists; do not overwrite')
    from src.document_parser import DocumentParser
    from src.semantic_evidence_extractor import SYSTEM_PROMPT, build_source_map
    from src.rag_evidence_adapter import build_messages
    p05, p06, p08 = map(load, (P05, P06, P08))
    packet = p06['knowledge_packet']
    hold_manifest = load(HOLD)
    require(hold_manifest['knowledge_packet'] == packet, 'Holdout knowledge packet differs')
    require(fingerprint(hold_manifest['fingerprints']) == hold_manifest['fingerprints'], 'Original P11-08 frozen configuration changed')
    assets = [DEV, HOLD, P05, P06, P08, Path(__file__), Path('app.py')]
    assets += [Path('src') / f for f in (
        'document_parser.py', 'semantic_evidence_extractor.py', 'rag_evidence_adapter.py',
        'rule_engine.py', 'assessment_assistant.py', 'safe_review.py', 'review_batch.py',
        'review_workflow.py', 'evidence_pipeline.py', 'project_evidence_fusion.py',
        'evidence_fusion.py', 'structured_evidence_extractor.py', 'text_evidence_extractor.py')]
    assets += [Path('scripts') / f for f in (
        'p11_05_semantic_test.py', 'p11_06_rag_semantic_test.py', 'p11_08_holdout_test.py',
        'p12_01_project_fusion_test.py', 'p12_01b_safe_review_test.py',
        'p12_02a_review_batch_test.py', 'p12_02b_workflow_test.py')]
    assets += [Path('results') / f for f in (
        'p11_01_02_unseen_baseline.json', 'p11_03_structured_test.json',
        'p11_04_text_rule_test.json', 'p11_07_fusion_test.json',
        'p12_01_project_fusion_test.json', 'p12_01b_safe_review_test.json',
        'p12_02a_review_batch_test.json', 'p12_02b_workflow_test.json')]
    # Basic regression is archived by hash; the replay target is the 22 semantic cases.
    assets += tree(Path('evidence/p11_dev'))
    assets += tree(ui_dir)
    require((Path(ui_dir) / 'acceptance_result.json').is_file(), 'Missing UI acceptance_result.json')
    cases = []
    parser = DocumentParser()
    for split, manifest_path, previous, hist, count, project in (
        ('dev', DEV, p05, p06, 10, 'PROJECT-P11-SEMANTIC-001'),
        ('holdout', HOLD, p08, p08, 12, 'PROJECT-P11-HOLDOUT-001')):
        manifest = load(manifest_path)
        files = index(manifest['files'], 'case_id')
        old = index(previous['records'], 'case_id')
        history = index(hist['records'], 'case_id')
        defs = index(manifest['definitions'], 'case_id')
        require(len(defs) == count and set(defs) == set(files) == set(old) == set(history), 'Case inventory mismatch')
        for cid, definition in defs.items():
            path = Path(files[cid]['path'])
            sha = digest(path)
            require(sha == files[cid]['sha256'] == old[cid]['file_sha256'] == history[cid]['file_sha256'], f'Changed file: {cid}')
            gold = definition['expected']
            require(gold == old[cid]['expected'] == history[cid]['expected'], f'Oracle mismatch: {cid}')
            parsed = parser.parse(path, project, cid)
            require(parsed['sha256'] == sha and parsed['blocks'] == old[cid]['parsed_blocks'], f'Parser drift: {cid}')
            sources = build_source_map(parsed)
            evidence = '\n\n'.join(f"[{ref}]\n位置：{block['location']}\n内容：{block['content']}" for ref, block in sources.items())
            a3 = [{'role':'system','content':SYSTEM_PROMPT}, {'role':'user','content':'请从以下证据材料抽取事实：\n\n'+evidence}]
            a4, _ = build_messages(parsed, packet)
            cases.append({'split':split,'case_id':cid,'path':str(path),'sha256':sha,'expected':gold,
                          'parsed':parsed,'sources':sources,'messages':{'A3':a3,'A4':a4},
                          'historical':{m:historical_output(history[cid],m) for m in ('A3','A4')}})
            assets.append(path)
    require(len({c['sha256'] for c in cases}) == 22, 'Duplicate file hash in semantic suite')
    model_registry = {name: {'path':str(path),'files':model_hash(path)} for name,path in BASE_MODELS.items()}
    save_new(FREEZE, {'schema':'p13_v1','created_at':datetime.now(timezone.utc).isoformat(),
                      'scope':'synthetic_regression_only','cases':cases,'knowledge_packet':packet,
                      'model_registry':model_registry,'assets':fingerprint(assets),'environment':env_info(),
                      'generation':{'do_sample':False,'enable_thinking':False,'max_input_tokens':2048,'max_new_tokens':512,'dtype':'bfloat16'}})
    print('Frozen semantic cases: 22 (dev=10, holdout=12)')
    print('Freeze SHA256:', digest(FREEZE))
    print('P13 freeze: CREATED')


def verify():
    data = load(FREEZE)
    require(data['schema'] == 'p13_v1', 'Unknown freeze schema')
    require(fingerprint(data['assets']) == data['assets'], 'Frozen source or asset changed')
    require(len(data['cases']) == 22, 'Invalid case count')
    # Model directories are checked when selected for execution, not on each verification.
    return data


def pair_counts(rows):
    return Counter((x['object_id'],x['value']) for x in rows)


def signature(output):
    return Counter((x['object_id'],x['value'],tuple(sorted((b['block_id'],b['location'],b['content']) for b in x['source_blocks']))) for x in output['candidates'])


def evaluate(gold, out):
    a,b = pair_counts(gold),pair_counts(out['candidates'])
    tp = sum((a & b).values()); fp = sum((b-a).values()); fn = sum((a-b).values())
    coverage = sum(any(x['object_id']==g['object_id'] and x['value'] is g['value'] and set(g['required_locations']).issubset({s['location'] for s in x['source_blocks']}) for x in out['candidates']) for g in gold)
    ok = out['contract_status']=='PASS'
    return {'tp':tp,'fp':fp,'fn':fn,'grounded_tp':coverage,'contract_pass':ok,
            'exact_match':a==b and ok,'negative':not gold,'no_emitted_fact':not b,
            'inference_error':out['contract_status']=='INFERENCE_ERROR'}


def summarize(rows):
    sums = {k:sum(r[k] for r in rows) for k in ('tp','fp','fn','grounded_tp')}
    t,f,n = (sums[k] for k in ('tp','fp','fn'))
    ratio = lambda a,b: a/b if b else None
    neg = [r for r in rows if r['negative']]
    return {**sums,'precision':ratio(t,t+f),'recall':ratio(t,t+n),'f1':ratio(2*t,2*t+f+n),
            'source_coverage':ratio(sums['grounded_tp'],t),'cases':len(rows),
            'contract_pass_count':sum(r['contract_pass'] for r in rows),
            'inference_error_count':sum(r.get('inference_error',False) for r in rows),
            'exact_match_count':sum(r['exact_match'] for r in rows), 'negative_total':len(neg),
            'negative_correct':sum(r['exact_match'] for r in neg),
            'negative_no_emitted_fact':sum(r['no_emitted_fact'] for r in neg)}


def run(model_path, run_id):
    require(re.fullmatch(r'[A-Za-z0-9_-]+',run_id) is not None, 'Invalid run ID')
    output_path = ROOT/'runs'/f'{run_id}.json'
    require(not output_path.exists(), 'Run ID exists; choose a new ID')
    data = verify()
    from src.semantic_evidence_extractor import SemanticEvidenceExtractor, validate_response, SemanticContractError
    import torch
    path = Path(model_path)
    hashes = model_hash(path)
    matched = [k for k,v in data['model_registry'].items() if v['files']==hashes]
    for name, info in data['model_registry'].items():
        if path.resolve()==Path(info['path']).resolve():
            require(hashes==info['files'], f'Frozen model changed: {name}')
    model = SemanticEvidenceExtractor(model_path=str(path))
    records = []
    for i, case in enumerate(data['cases']):
        record = {'split':case['split'],'case_id':case['case_id'],'expected':case['expected']}
        for method in (('A3','A4') if i%2==0 else ('A4','A3')):
            try:
                inference = model.generate(case['messages'][method])
            except Exception as exc:
                inference = {'raw_output':None,'inference_error_type':type(exc).__name__}
                candidates,status,error = [],'INFERENCE_ERROR',str(exc)
            else:
                try:
                    candidates = validate_response(inference['raw_output'],case['parsed'],case['sources'])
                    status,error = 'PASS',None
                except SemanticContractError as exc:
                    candidates,status,error = [],'REVIEW_REQUIRED',str(exc)
            require(all(c['verified'] is False for c in candidates), 'Unexpected approval')
            out = {**inference,'candidates':candidates,'contract_status':status,'contract_error':error}
            old = case['historical'][method]
            record[method] = {'output':out,'metrics':evaluate(case['expected'],out),
                'same_facts_and_contract':pair_counts(candidates)==pair_counts(old['candidates']) and status==old['contract_status'],
                'same_sources_and_contract':signature(out)==signature(old) and status==old['contract_status'],
                'same_raw_output':out['raw_output']==old['raw_output']}
        records.append(record)
        print(case['split'],case['case_id'],{m:record[m]['metrics'] for m in ('A3','A4')},flush=True)
    metrics = {}
    for split in ('dev','holdout'):
        metrics[split] = {}
        for method in ('A3','A4'):
            rows=[r[method] for r in records if r['split']==split]
            metrics[split][method]={**summarize([r['metrics'] for r in rows]),
                **{k:sum(r[k] for r in rows) for k in ('same_facts_and_contract','same_sources_and_contract','same_raw_output')}}
    require(model_hash(path)==hashes,'Model changed during run')
    verify()
    save_new(output_path,{'run_id':run_id,'freeze_sha256':digest(FREEZE),'model_path':str(path),
        'model_hashes':hashes,'matched_frozen_models':matched,'environment':env_info(),
        'gpu':torch.cuda.get_device_name(0),'cuda':torch.version.cuda,'metrics':metrics,'records':records,
        'status':('EXPERIMENT_COMPLETED_WITH_INFERENCE_ERRORS' if any(r[m]['metrics']['inference_error'] for r in records for m in ('A3','A4')) else 'EXPERIMENT_COMPLETED'),'automatic_approval':False})
    print(json.dumps(metrics,ensure_ascii=False,indent=2))
    print('Saved:',output_path)


def self_test():
    g=[{'object_id':'DB-01','value':True,'required_locations':['P1','P2']}]
    c={'object_id':'DB-01','value':True,'source_blocks':[{'block_id':'1','location':'P1','content':'DB-01'}]}
    out={'candidates':[c],'contract_status':'PASS'}
    r=evaluate(g,out)
    require(r['tp']==1 and r['grounded_tp']==0 and r['exact_match'],'source coverage test')
    neg=evaluate([],{'candidates':[],'contract_status':'REVIEW_REQUIRED'})
    require(neg['no_emitted_fact'] and not neg['exact_match'],'contract failure must not count as correct abstention')
    wrong=evaluate(g,{'candidates':[{**c,'value':False}],'contract_status':'PASS'})
    require(wrong['fp']==1 and wrong['fn']==1 and wrong['tp']==0,'wrong polarity test')
    require(summarize([r,wrong])['f1']==0.5,'micro F1 test')
    print('P13 metric self-test: 4/4 PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='command',required=True)
    f=sub.add_parser('freeze'); f.add_argument('--ui-dir',default='results/p12_03_ui_acceptance')
    sub.add_parser('verify'); sub.add_parser('self-test')
    r=sub.add_parser('run'); r.add_argument('--model-path',required=True); r.add_argument('--run-id',required=True)
    a=p.parse_args()
    if a.command=='freeze': freeze(Path(a.ui_dir))
    elif a.command=='verify': verify(); print('P13 frozen assets: VERIFIED')
    elif a.command=='self-test': self_test()
    else: run(a.model_path,a.run_id)
