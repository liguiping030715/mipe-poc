"""P12-02B: single-user synthetic PoC assessment/report gate."""
from copy import deepcopy
from src.evidence_pipeline import content_hash
from src.safe_review import apply_review, ReviewError
from src.rule_engine import RuleEngine
from src.assessment_assistant import build_context, render_report


def current_review(project_id, batch, raw_files, objects, batch_id, decisions):
    if not isinstance(batch, dict) or not batch.get('documents'):
        raise ReviewError('No current evidence batch')
    review = apply_review(project_id, batch['documents'], raw_files, objects, batch_id, decisions)
    if review['snapshot_id'] != batch['review_view']['snapshot_id']:
        raise ReviewError('STALE batch snapshot')
    return review


def build_assessment(project_id, batch, raw_files, objects, batch_id, decisions,
                     knowledge, scoped_objects, inventory_complete):
    review = current_review(project_id, batch, raw_files, objects, batch_id, decisions)
    if (not isinstance(scoped_objects, list) or len(set(scoped_objects)) != len(scoped_objects)
            or not set(scoped_objects).issubset(objects)):
        raise ReviewError('Invalid assessment scope')
    scope = [{'evidence_id': f'UI-SCOPE-{obj}', 'project_id': project_id,
              'object_id': obj, 'evidence_type': 'SCOPE', 'field': 'requires_confidentiality',
              'value': True, 'verified': True, 'review_mode': 'synthetic_demo',
              'source_ref': f'synthetic_ui_scope_review/{obj}'} for obj in sorted(scoped_objects)]
    evidence = scope + review['verified_facts']
    result = RuleEngine(knowledge).evaluate(project_id, objects, evidence, inventory_complete)
    context = build_context('请分析数据库存储保密性核查结果。', knowledge, result, evidence)
    return {'snapshot_id': review['snapshot_id'], 'decisions_sha256': content_hash(decisions),
            'knowledge_sha256': content_hash(knowledge), 'scoped_objects': sorted(scoped_objects),
            'inventory_complete': inventory_complete, 'result': result, 'context': context}


def require_current_assessment(project_id, batch, raw_files, objects, batch_id, decisions,
                               knowledge, assessment):
    if not isinstance(assessment, dict):
        raise ReviewError('No current assessment')
    fresh = build_assessment(project_id, batch, raw_files, objects, batch_id, decisions,
                             knowledge, assessment['scoped_objects'], assessment['inventory_complete'])
    if content_hash(fresh) != content_hash(assessment):
        raise ReviewError('STALE or changed assessment; rerun deterministic assessment')
    return fresh


def current_report(project_id, batch, raw_files, objects, batch_id, decisions, knowledge, assessment):
    fresh = require_current_assessment(project_id, batch, raw_files, objects, batch_id,
                                       decisions, knowledge, assessment)
    return render_report(fresh['context'])
