"""Real local parser + review + rule + report regression; injected model faults."""
import ast
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from docx import Document
from src.document_parser import DocumentParser
from src.evidence_pipeline import EvidencePipeline
from src.review_batch import prepare_review_batch
from src.safe_review import ReviewError
from src.review_workflow import current_review, build_assessment, current_report, require_current_assessment
from src.rag_evidence_adapter import retrieve_packet, rag_extract, build_messages

P = 'PROJECT-P12-02B'
OBJECTS = ['DB-01', 'DB-02', 'DB-03', 'DB-04']
knowledge = next(k for k in json.loads(Path('knowledge_base/demo_units.json').read_text(encoding='utf-8'))
                 if (k['knowledge_id'], k['version']) == ('MIPE-DEMO-001', '0.1.0'))
results = []

def check(name, ok):
    if not ok:
        raise AssertionError(name)
    results.append({'test': name, 'passed': True})
    print(name + ': PASS')

def rejected(fn):
    try:
        fn()
    except ReviewError:
        return True
    return False

with TemporaryDirectory() as temp:
    docs, raw = [], {}
    parser = DocumentParser()
    pipeline = EvidencePipeline(P)
    for did, sentence in [
        ('D1', '数据库DB-01目前已启用存储加密功能。'),
        ('D2', 'DB-02计划启用存储加密，目前状态尚未核实。'),
        ('D3', '数据库DB-03目前未启用存储加密功能。'),
        ('D4', 'DB-04当前存储加密状态未知。')]:
        path = Path(temp) / (did + '.docx')
        d = Document(); d.add_paragraph(sentence); d.save(path)
        docs.append(parser.parse(path, P, did))
        raw[did] = {'filename': path.name, 'data': path.read_bytes()}

    def injected(parsed):
        vals = {'D1': ('DB-01', False), 'D2': ('DB-02', True)}
        if parsed['document_id'] not in vals:
            return {'contract_status': 'PASS', 'raw_output': '{"facts":[]}', 'candidates': []}
        oid, value = vals[parsed['document_id']]
        c = pipeline.make_candidate(parsed, parsed['blocks'], oid, 'encryption_enabled', value, 'INSPECTION_DECLARATION')
        c.pop('candidate_id'); c['extraction_method'] = 'INJECTED_TEST_MODEL'
        return {'contract_status': 'PASS', 'raw_output': 'injected test candidate', 'candidates': [c]}

    batch = prepare_review_batch(P, docs, raw, OBJECTS, 1, injected)
    view = batch['review_view']
    def group(queue, oid):
        return next(g for g in view['queues'][queue] if g['object_id'] == oid)
    def decision(g, action, method=None):
        cid = next(p['candidate']['candidate_id'] for p in g['proposals'] if p['method']==method) if method else None
        return {'project_id': P, 'snapshot_id': view['snapshot_id'], 'group_id': g['group_id'],
                'reviewer_id': 'DEMO-REVIEWER', 'decision': action, 'reason': 'synthetic review test',
                'confirmed': True, 'candidate_id': cid}
    def args(ds, b=batch, r=raw, n=1):
        return (P, b, r, OBJECTS, n, ds)
    def assess(ds):
        return build_assessment(*args(ds), knowledge, OBJECTS, True)
    def field(a, oid):
        obj = next(x for x in a['result']['objects'] if x['object_id']==oid)
        return next(x for x in obj['conditions'] if x['field']=='encryption_enabled')
    def report(ds, a):
        return current_report(*args(ds), knowledge, a)

    wrong_plan = group('priority_review', 'DB-02')
    disagreement = group('model_disagreements', 'DB-01')
    ordinary = group('ordinary_review', 'DB-03')
    check('T01 Wrong plan is pending, not verified', wrong_plan['value'] is True and not current_review(*args([]))['verified_facts'])
    empty = assess([])
    check('T02 No decision means all E01 unknown', all(field(empty, oid)['status']=='UNKNOWN' for oid in OBJECTS))
    reject_plan = decision(wrong_plan, 'REJECT')
    rejected_plan = assess([reject_plan])
    check('T03 Reject plan leaves E01 unknown', field(rejected_plan,'DB-02')['status']=='UNKNOWN')
    check('T04 Reject plan cannot change deterministic report', report([],empty)==report([reject_plan],rejected_plan))
    check('T05 Reject audit retained', any(x['decision']=='REJECT' and x['object_id']=='DB-02' for x in current_review(*args([reject_plan]))['review_records']))
    check('T06 Ordinary approval cannot bypass disagreement', rejected(lambda: assess([decision(disagreement,'APPROVE','RULE')])))
    resolve = decision(disagreement,'RESOLVE','RULE')
    approve = decision(ordinary,'APPROVE','RULE')
    selected = [reject_plan, resolve, approve]
    a = assess(selected)
    check('T07 Explicit resolution restores rule fact', field(a,'DB-01')['status']=='PASS' and field(a,'DB-01')['actual'] is True)
    check('T08 Confirmed negative fact creates defect', field(a,'DB-03')['status']=='FAIL' and [d['object_id'] for d in a['result']['confirmed_defects']]==['DB-03'])
    check('T09 Missing extraction stays unknown', field(a,'DB-04')['status']=='UNKNOWN')
    check('T10 Missing E02/E03 prevents overall PASS', a['result']['status']=='UNKNOWN')
    text = report(selected,a)
    ev = current_review(*args(selected))['verified_facts']
    negative = next(x for x in ev if x['object_id']=='DB-03')
    check('T11 Report includes confirmed defect source', negative['source_ref'] in text and negative['evidence_id'] in text)
    check('T12 Wrong plan and wrong model IDs absent from report', all('EV-'+p['candidate']['candidate_id'] not in text for g in [wrong_plan,disagreement] for p in g['proposals'] if p['method']=='MODEL'))
    check('T13 Revoked approval invalidates report', rejected(lambda: report([reject_plan,resolve],a)))
    check('T14 Changed upload batch invalidates approval', rejected(lambda: current_review(*args(selected,n=2))))
    tamper=deepcopy(raw); tamper['D1']['data']+=b'changed'
    check('T15 Changed bytes block report', rejected(lambda: current_report(*args(selected,r=tamper),knowledge,a)))
    changed=deepcopy(a); changed['context']['status']='PASS'
    check('T16 Tampered cached context rejected', rejected(lambda: report(selected,changed)))
    check('T17 Repeated evaluation equal', a==assess(selected))
    class FakeRetriever:
        def search(self, query, **kwargs):
            assert kwargs=={'top_k':3,'domain':'应用和数据安全','object_type':'database'}
            return [{'knowledge':knowledge}]
    packet=retrieve_packet(FakeRetriever())
    check('T18 RAG packet does not carry decision or expected answer', set(packet)=={'knowledge_id','version','assessment_item','target_field','evidence_types','knowledge_status'})
    class FakeModel:
        def __init__(self, raw): self.raw=raw
        def generate(self, messages): return {'raw_output':self.raw}
    good=rag_extract(docs[0],FakeModel('{"facts":[{"object_id":"DB-01","value":true,"source_refs":["B1"]}]}'),packet)
    check('T19 RAG adapter reuses strict contract', good['contract_status']=='PASS' and good['candidates'][0]['verified'] is False)
    bad=rag_extract(docs[0],FakeModel('{"facts":[{"object_id":"DB-02","value":true,"source_refs":["B1"]}]}'),packet)
    check('T20 RAG adapter rejects object absent from sources', bad['contract_status']=='REVIEW_REQUIRED' and not bad['candidates'])
    malformed=rag_extract(docs[0],FakeModel('not json'),packet)
    check('T21 RAG adapter preserves invalid raw output', malformed['raw_output']=='not json' and not malformed['candidates'])
    unknownref=rag_extract(docs[0],FakeModel('{"facts":[{"object_id":"DB-01","value":true,"source_refs":["B999"]}]}'),packet)
    check('T22 RAG adapter rejects nonexistent references', unknownref['contract_status']=='REVIEW_REQUIRED' and not unknownref['candidates'])
    app=ast.parse(Path('app.py').read_text(encoding='utf-8'))
    check('T23 App has no legacy materialization call', not any(isinstance(n,ast.Attribute) and n.attr=='materialize_verified' for n in ast.walk(app)))
    check('T24 App calls gated assessment and report verification', {'build_assessment','require_current_assessment','prepare_review_batch','current_review'}.issubset({n.func.id for n in ast.walk(app) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)}))

out=Path('results/p12_02b_workflow_test.json'); out.parent.mkdir(exist_ok=True,parents=True)
out.write_text(json.dumps({'experiment':'P12-02B','status':'PASS','tests':results,'total_tests':24,'passed_tests':len(results),'model_inference':'INJECTED_ONLY','browser_tested':False,'production_enabled':False},ensure_ascii=False,indent=2),encoding='utf-8')
print(f'Tests: {len(results)} / 24'); print('Results saved:',out); print('P12-02B Workflow regression: PASS')
