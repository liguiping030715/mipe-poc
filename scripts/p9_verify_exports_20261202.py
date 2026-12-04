"""Verify the actual P9 browser downloads; never rewrites application/model files."""
import copy
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.assessment_assistant import OutputValidationError, validate_output

downloads = Path('/mnt/c/Users/liguiping/Downloads')
out = ROOT / 'results' / 'p9_acceptance_20261202_2054'
out.mkdir(exist_ok=True)
names = ['MIPE_demo_assessment.md', 'MIPE_demo_assessment.json', 'MIPE_model_draft.json']
for name in names:
    shutil.copy2(downloads / name, out / name)
result = json.loads((out / names[1]).read_text(encoding='utf-8'))
draft = json.loads((out / names[2]).read_text(encoding='utf-8'))
report = (out / names[0]).read_text(encoding='utf-8')
checks = []

def check(name, condition):
    assert condition, name
    checks.append({'check': name, 'passed': True})

check('Exported rule status UNKNOWN', result['status'] == 'UNKNOWN')
check('Exported object statuses', {o['object_id']: o['status'] for o in result['objects']} == {
    'DB-01': 'UNKNOWN', 'DB-02': 'UNKNOWN', 'DB-03': 'UNKNOWN', 'DB-04': 'FAIL'})
check('One DB-04 defect', len(result['confirmed_defects']) == 1 and result['confirmed_defects'][0]['object_id'] == 'DB-04')
check('Four pending objects', result['pending_objects'] == ['DB-01', 'DB-02', 'DB-03', 'DB-04'])
check('Simulation boundary', result['production_enabled'] is False and result['mode'] == 'synthetic_demo_only')
check('M3 actual inference metrics', draft['inference']['prompt_tokens'] == 417 and draft['inference']['generated_tokens'] == 240 and draft['inference']['inference_seconds'] > 0)
check('Contract failure exported', draft['contract'] == 'REVIEW_REQUIRED' and draft['validation_error'] == 'Invalid reference type')
check('Semantic review unverified', draft['semantic_review'] == 'UNVERIFIED')
check('Deterministic report contains traceable defect', 'D1 DB-04' in report and 'Sheet:Database!A5' in report and 'Sheet:Database!B5' in report)
check('Model prose excluded from report', json.loads(draft['inference']['response'])['draft'] not in report)

context = {'status': result['status'], 'defects': [{'ref': 'D1'}], 'pending': [{'ref': f'P{i}'} for i in range(1, 5)]}
before = copy.deepcopy(context)
try:
    validate_output(draft['inference']['response'], context)
except OutputValidationError as error:
    check('Actual M3 response rejected again', str(error) == 'Invalid reference type')
else:
    raise AssertionError('Actual M3 response was accepted')
check('Validator does not mutate context', context == before)
valid = {'status': 'UNKNOWN', 'defect_refs': ['D1'], 'pending_refs': ['P1', 'P2', 'P3', 'P4'], 'draft': '需补充算法及使用方式、密钥管理证据。'}
check('Valid string-reference control accepted', validate_output(json.dumps(valid, ensure_ascii=False), context) == valid)
for label, patch, expected in [
    ('Changed rule status', {'status': 'PASS'}, 'Rule status mismatch'),
    ('Missing defect', {'defect_refs': []}, 'Missing or invented reference: defect_refs'),
    ('Invented reference', {'defect_refs': ['D9']}, 'Missing or invented reference: defect_refs'),
    ('Duplicate reference', {'pending_refs': ['P1', 'P1', 'P2', 'P3', 'P4']}, 'Duplicate reference'),
]:
    invalid = {**valid, **patch}
    try:
        validate_output(json.dumps(invalid, ensure_ascii=False), context)
    except OutputValidationError as error:
        check(label + ' rejected', str(error) == expected)
    else:
        raise AssertionError(label)

ui = [
    ('01', 'Streamlit启动', 'PASS', 'http://localhost:8501 页面正常打开；测试使用独立浏览器会话。'),
    ('02', '概览知识单元', 'PASS', '显示6条知识单元。'),
    ('03', '相关知识检索', 'PASS', '数据库存储保密性问题首个候选为MIPE-DEMO-001，后续为004、002。'),
    ('04', '真实M3知识问答', 'PASS', '调用M3生成回答，页面提示语义正确性尚未审核。'),
    ('05', '八份证据上传', 'PASS', 'PDF、DOCX、XLSX、两张PNG和三份PCAP均完成解析。'),
    ('06', '候选事实提取', 'PASS', '8份文件产生20条候选事实，初始已审批事实为0。'),
    ('07', '未审批事实隔离', 'PASS', '确认四个对象适用且清单完整后执行规则：0项确认缺陷，四对象缺少存储配置证据。'),
    ('08', '四条模拟审批', 'PASS', '选择Excel中DB-01/02/03=True、DB-04=False，勾选模拟核查确认；保存4条审批事实。'),
    ('09', 'DB-04缺陷识别', 'PASS', 'DB-04为FAIL，已确认encryption_enabled=False缺陷，包含单元格溯源。'),
    ('10', '整体状态和待核查', 'PASS', '整体UNKNOWN；DB-01/02/03为UNKNOWN；1项缺陷、4项待核查。'),
    ('11', '真实M3推理及契约', 'REVIEW_REQUIRED', '推理成功；输出ref对象数组，严格校验拒绝：Invalid reference type。'),
    ('12', '模型失败隔离', 'PASS', '模型契约失败后规则结果和导出结果保留UNKNOWN、1缺陷、4待核查。'),
    ('13', '报告及记录下载', 'PASS', '三个下载按钮均触发真实下载；导出文件通过本脚本核对。'),
    ('14', '重上传失效处理', 'PASS', '新批次仅上传Excel：1文件7候选、0审批；报告页显示请先完成缺陷辅助判定，无旧报告或模型下载按钮。'),
]
summary = {
    'tested_at': datetime.now(ZoneInfo('Asia/Singapore')).isoformat(),
    'scope': 'P9 browser acceptance plus independent verification of actual downloads',
    'application_source_modified': False,
    'ui_total': len(ui), 'ui_pass': 13, 'ui_review_required': 1,
    'engineering_flow': 'PASS', 'model_output_contract': draft['contract'],
    'model_semantic_correctness': 'UNVERIFIED',
    'ui_checks': [dict(zip(['id', 'check', 'result', 'observed'], row)) for row in ui],
    'export_and_validator_checks': checks,
    'inference_metrics': {k: v for k, v in draft['inference'].items() if k != 'response'},
    'artifacts': {n: {'bytes': (out/n).stat().st_size, 'sha256': hashlib.sha256((out/n).read_bytes()).hexdigest()} for n in names},
    'limitations': ['单次模拟项目验收，不代表专业能力准确率或正式密评验收。', '知识问答语义未作专家审核。', '未重新运行P8-09脚本；本次通过P9页面调用实际M3并独立复核其导出。', 'Excel和PCAP在页面显示PARSED_WITH_WARNINGS；已提取候选，但未将警告解读为正式合规证据。'],
    'final_test_session': '替换批次保留1份Excel、7候选、0审批；旧判定、报告和模型草稿已失效。其他用户浏览器会话未操作。',
}
(out / 'acceptance.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
lines = ['# P9 实际网页验收记录', '', f"测试时间：{summary['tested_at']}", '',
         '工程链路通过。14项检查中13项通过，1项为M3输出契约待复核（REVIEW_REQUIRED）。应用源码及模型未修改。', '',
         '| 编号 | 检查 | 结果 | 实际观察 |', '|---|---|---|---|']
lines.extend(f'| {i} | {name} | {state} | {note} |' for i, name, state, note in ui)
lines += ['', f'导出文件与校验器补充检查：{len(checks)}/{len(checks)}通过。', '',
          'M3：417输入token、240输出token、6.5382秒、峰值显存1230.83 MiB。引用列表要求字符串，实际输出对象数组，校验器正确拒绝。', '',
          '原始导出：MIPE_demo_assessment.md、MIPE_demo_assessment.json、MIPE_model_draft.json。同目录acceptance.json包含完整检查和文件SHA-256。', '',
          *summary['limitations'], '', summary['final_test_session']]
(out / 'acceptance_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
print(json.dumps({'output': str(out), 'ui_pass': 13, 'ui_review_required': 1, 'supplemental_checks_passed': len(checks), 'model_contract': draft['contract']}, ensure_ascii=False))
