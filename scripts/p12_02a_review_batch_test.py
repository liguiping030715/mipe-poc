"""Real DOCX/XLSX parser and extraction integration; injected model outputs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from copy import deepcopy
from docx import Document
from openpyxl import Workbook
from src.document_parser import DocumentParser
from src.evidence_pipeline import EvidencePipeline
from src.safe_review import apply_review, ReviewError
from src.review_batch import prepare_review_batch

P = 'PROJECT-P12-02A'
OBJECTS = ['DB-01', 'DB-02', 'DB-03']
parser = DocumentParser()
pipeline = EvidencePipeline(P)
tests = []

def check(name, ok):
    if not ok:
        raise AssertionError(name)
    tests.append({'test': name, 'passed': True})
    print(name + ': PASS')

def model_candidate(parsed, oid, value):
    c = pipeline.make_candidate(parsed, parsed['blocks'], oid, 'encryption_enabled', value, 'INSPECTION_DECLARATION')
    c.pop('candidate_id')
    c['extraction_method'] = 'INJECTED_TEST_MODEL'
    return c

def output(candidates):
    return {'contract_status': 'PASS', 'raw_output': 'synthetic test response', 'candidates': candidates}

with TemporaryDirectory() as folder:
    docs, raw = [], {}
    for did, sentence in [('D1', '数据库DB-01目前已启用存储加密功能。'),
                          ('D2', 'DB-02计划启用存储加密，目前状态尚未核实。')]:
        path = Path(folder) / (did + '.docx')
        d = Document(); d.add_paragraph(sentence); d.save(path)
        docs.append(parser.parse(path, P, did))
        raw[did] = {'filename': path.name, 'data': path.read_bytes()}
    path = Path(folder) / 'D3.xlsx'
    w = Workbook(); s = w.active; s.title = '配置记录'
    s.append(['数据库实例编号', '存储加密状态']); s.append(['DB-03', '关闭']); w.save(path)
    docs.append(parser.parse(path, P, 'D3'))
    raw['D3'] = {'filename': path.name, 'data': path.read_bytes()}

    def prepare(model=None, files=None, batch=1):
        return prepare_review_batch(P, docs, raw if files is None else files, OBJECTS, batch, model)

    def groups(result, queue):
        return result['review_view']['queues'][queue]

    base = prepare()
    check('T01 Real text rule enters ordinary queue', any(g['object_id']=='DB-01' and g['value'] is True for g in groups(base, 'ordinary_review')))
    check('T02 Enhanced spreadsheet rule enters ordinary queue', any(g['object_id']=='DB-03' and g['value'] is False for g in groups(base, 'ordinary_review')))
    check('T03 Plan does not become rule fact', not any(g['object_id']=='DB-02' for g in groups(base, 'ordinary_review')))
    check('T04 Model disabled by default', all(d['status']=='MODEL_DISABLED' for d in base['diagnostics']))
    check('T05 No approval on extraction', not base['verified_facts'])
    def wrong(parsed):
        if parsed['document_id']=='D1':
            return output([model_candidate(parsed, 'DB-01', False)])
        return output([model_candidate(parsed, 'DB-02', True)])
    mixed = prepare(wrong)
    check('T06 Rule and model disagreement retained', len(groups(mixed, 'model_disagreements')) == 1 and groups(mixed, 'model_disagreements')[0]['rule_values']==[True])
    check('T07 Wrong plan remains priority review', len(groups(mixed, 'priority_review'))==1 and groups(mixed, 'priority_review')[0]['object_id']=='DB-02')
    check('T08 No model invocation for spreadsheet', mixed['diagnostics'][2]['status']=='MODEL_FORMAT_NOT_ENABLED')
    check('T09 No decisions means no facts', not apply_review(P, mixed['documents'], raw, OBJECTS, 1, [])['verified_facts'])
    def bad_reference(parsed):
        c = model_candidate(parsed, 'DB-01' if parsed['document_id']=='D1' else 'DB-02', True)
        c['source_blocks'][0]['block_id'] = 'MISSING'
        return output([c])
    bad = prepare(bad_reference)
    check('T10 Bad model references quarantined', all(d['status']=='MODEL_REVIEW_REQUIRED' for d in bad['diagnostics'][:2]) and not any(e['model_candidates'] for e in bad['documents']))
    check('T11 Rules survive invalid model candidates', bad['review_view']['snapshot_id']==base['review_view']['snapshot_id'])
    malformed = prepare(lambda d: {'contract_status':'REVIEW_REQUIRED','raw_output':'not json','candidates':[]})
    check('T12 Invalid JSON result retained without facts', all(d['raw_output']=='not json' and d['status']=='MODEL_REVIEW_REQUIRED' for d in malformed['diagnostics'][:2]))
    def failure(_):
        raise RuntimeError('simulated inference failure')
    failed = prepare(failure)
    check('T13 Inference failure preserves rule path', failed['review_view']['snapshot_id']==base['review_view']['snapshot_id'] and failed['diagnostics'][0]['error_type']=='RuntimeError')
    tampered = deepcopy(raw); tampered['D1']['data'] += b'bad'
    try:
        prepare(files=tampered)
    except ReviewError:
        rejected = True
    else:
        rejected = False
    check('T14 Modified raw file fails closed', rejected)
    check('T15 Repeatable extraction snapshot', prepare()['review_view']['snapshot_id']==base['review_view']['snapshot_id'])
    check('T16 New batch invalidates snapshot', prepare(batch=2)['review_view']['snapshot_id']!=base['review_view']['snapshot_id'])

report = {'experiment':'P12-02A','tests':tests,'passed_tests':len(tests),'total_tests':16,
          'automatic_approval':False,'model_inference':'INJECTED_TEST_OUTPUTS_ONLY','status':'PASS'}
path = Path('results/p12_02a_review_batch_test.json'); path.parent.mkdir(parents=True,exist_ok=True)
path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('Tests:',len(tests),'/ 16'); print('Results saved:',path); print('P12-02A Review batch: PASS')
