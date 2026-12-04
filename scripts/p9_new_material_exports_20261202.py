"""Archive and verify the real UI downloads for the new two-defect case."""
import copy
import hashlib
import importlib.util
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.assessment_assistant import validate_output, OutputValidationError

out = ROOT/'results/new_material_20261202'
fixture = ROOT/'outputs/new_material_20261202/new_database_config.xlsx'
for old, new in [
    ('MIPE_demo_assessment (1).md', 'assessment_report.md'),
    ('MIPE_demo_assessment (1).json', 'assessment_result.json'),
    ('MIPE_model_draft (1).json', 'model_draft.json'),
]:
    shutil.copy2(Path('/mnt/c/Users/liguiping/Downloads')/old, out/new)
result = json.loads((out/'assessment_result.json').read_text(encoding='utf-8'))
draft = json.loads((out/'model_draft.json').read_text(encoding='utf-8'))
report = (out/'assessment_report.md').read_text(encoding='utf-8')
candidates = json.loads((out/'candidates.json').read_text(encoding='utf-8'))
document = json.loads((out/'parsed_document.json').read_text(encoding='utf-8'))
checks = []
def check(name, condition):
    assert condition, name
    checks.append({'name':name, 'result':'PASS'})

before_path = ROOT/'outputs/new_material_20261202/document_parser.before.py'
spec = importlib.util.spec_from_file_location('original_parser', before_path)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
try:
    original.DocumentParser().parse(fixture,'PROJECT-DEMO-001','ORIGINAL')
except original.DocumentParseError as error:
    check('Original dimensionless-XLSX failure reproduced', str(error)=='Unknown worksheet dimensions')
else:
    raise AssertionError('Original failure not reproduced')

check('New fixture differs from old sample', hashlib.sha256(fixture.read_bytes()).hexdigest()!=hashlib.sha256((ROOT/'evidence/demo_documents/database_config.xlsx').read_bytes()).hexdigest())
check('New parsed document snapshot matches fixture', document['sha256']==hashlib.sha256(fixture.read_bytes()).hexdigest())
check('Six candidates, four booleans and two algorithms', len(candidates)==6 and sum(c['field']=='encryption_enabled' for c in candidates)==4)
check('Two enabled and two disabled', sum(c['value'] is True for c in candidates if c['field']=='encryption_enabled')==2 and sum(c['value'] is False for c in candidates if c['field']=='encryption_enabled')==2)
check('Overall UNKNOWN with complete inventory', result['status']=='UNKNOWN' and result['inventory_complete'] is True)
check('Expected four object statuses', {o['object_id']:o['status'] for o in result['objects']}=={'DB-01':'UNKNOWN','DB-02':'FAIL','DB-03':'FAIL','DB-04':'UNKNOWN'})
check('Exactly DB-02 and DB-03 encryption defects', [(d['object_id'],d['field'],d['actual']) for d in result['confirmed_defects']]==[('DB-02','encryption_enabled',False),('DB-03','encryption_enabled',False)])
check('Four objects pending', result['pending_objects']==['DB-01','DB-02','DB-03','DB-04'])
check('AES not promoted into verified compliance', next(o for o in result['objects'] if o['object_id']=='DB-04')['conditions'][1]['status']=='UNKNOWN')
check('Two defects traced to new file rows', 'Sheet:Database!B3' in report and 'Sheet:Database!B4' in report and document['sha256'] in report)
check('Previous DB-04 defect absent from report', '### D1 DB-04' not in report and '### D1 DB-02' in report and '### D2 DB-03' in report)
check('M3 executed', draft['inference']['inference_seconds']>0 and draft['inference']['generated_tokens']>0)
check('Contract failure isolated', draft['contract']=='REVIEW_REQUIRED' and draft['validation_error']=='Invalid reference type')
context = {'status':'UNKNOWN','defects':[{'ref':'D1'},{'ref':'D2'}],'pending':[{'ref':f'P{i}'} for i in range(1,5)]}
snapshot = copy.deepcopy(context)
try:
    validate_output(draft['inference']['response'],context)
except OutputValidationError as error:
    check('Actual new M3 output independently rejected', str(error)=='Invalid reference type')
else:
    raise AssertionError('Invalid output accepted')
check('Validation left rule context unchanged', context==snapshot)
check('Model prose excluded from deterministic report', json.loads(draft['inference']['response'])['draft'] not in report)
summary = {
    'tested_at':datetime.now(ZoneInfo('Asia/Singapore')).isoformat(),
    'fixture':str(fixture),'fixture_sha256':document['sha256'],
    'initial_result':'FAIL: Unknown worksheet dimensions',
    'fix':'Infer dimensions while reading; retain worksheet rectangle size bound.',
    'modified_application_file':'src/document_parser.py',
    'regression_checks':'New dimensionless workbook parsed; original demo workbook parsed; oversized sparse workbook rejected.',
    'ui_steps':['Uploaded original new file','Parsed 1 document / 6 candidates','Reviewed source cells and approved four synthetic encryption facts','Confirmed four applicable objects and complete inventory','Executed rule engine','Called real M3','Downloaded report, rule result and model validation record'],
    'assessment_status':result['status'], 'defects':['DB-02','DB-03'], 'pending_objects':result['pending_objects'],
    'checks':checks,'checks_passed':len(checks),
    'model_contract':draft['contract'],'validation_error':draft['validation_error'],
    'inference_metrics':{k:v for k,v in draft['inference'].items() if k!='response'},
    'limitations':['This is a new-content test under the existing fixed schema, not an arbitrary-format generalisation test.','No new RAG questions, PDFs, Word documents, screenshots, PCAPs or cross-document conflict cases tested in this run.','Expert semantic accuracy remains UNVERIFIED.'],
    'official_reference':'https://openpyxl.readthedocs.io/en/stable/optimized.html',
}
(out/'test_result.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
lines = ['# 新 Excel 材料实测记录','',f"测试时间：{summary['tested_at']}",'',
 '首次上传失败：Unknown worksheet dimensions。原解析器快照已复现该错误。修复后使用同一原始文件完成网页上传、审批、判定、M3推理和三个导出。','',
 '| 对象 | 加密状态 | 对象级结果 |','|---|---|---|',
 '| DB-01 | TRUE | UNKNOWN（证据不足） |','| DB-02 | FALSE | FAIL（不符合） |',
 '| DB-03 | FALSE | FAIL（不符合） |','| DB-04 | TRUE | UNKNOWN（证据不足） |','',
 '整体UNKNOWN；2项存储加密配置缺陷；4项待核查。AES只作为候选算法名称，未据此作出符合或不符合结论。','',
 '解析得到13个内容块、6条候选事实，审批4条加密状态。缺陷来源分别为Database工作表A3/B3、A4/B4，文件SHA-256见test_result.json。','',
 '修复：src/document_parser.py支持缺少工作表尺寸元数据的Excel，逐行推断范围并保留20000单元格矩形限制。原样例解析及超限稀疏工作表拒绝检查通过。','',
 'M3真实推理完成，引用字段仍输出对象数组，契约REVIEW_REQUIRED，错误Invalid reference type。严格校验和确定性报告保持有效。','',
 f'实际下载文件补充校验：{len(checks)}/{len(checks)}通过。','',
 '本次仅验证新内容在固定表头下的处理，不代表已验证任意密评报告、语义抽取能力或未见格式适应性。未开展新问题RAG测试。','',
 '[openpyxl工作表尺寸说明](https://openpyxl.readthedocs.io/en/stable/optimized.html)','']
(out/'test_report.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps({'checks_passed':len(checks),'model_contract':draft['contract'],'metrics':summary['inference_metrics'],'report':str(out/'test_report.md')},ensure_ascii=False))
