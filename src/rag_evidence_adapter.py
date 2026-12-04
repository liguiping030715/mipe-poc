"""P11-06 prompt and knowledge packet reused without importing experiment script."""
import json
from src.semantic_evidence_extractor import (
    SYSTEM_PROMPT, build_source_map, validate_response, SemanticContractError,
)

QUERY = '数据库重要数据存储保密性核查，存储加密配置及证据要求'


def retrieve_packet(retriever):
    hits = retriever.search(QUERY, top_k=3, domain='应用和数据安全', object_type='database')
    if not hits:
        raise ValueError('No applicable candidate knowledge')
    knowledge = hits[0]['knowledge']
    if (knowledge['knowledge_id'], knowledge['version']) != ('MIPE-DEMO-001', '0.1.0'):
        raise ValueError('Unexpected knowledge version')
    if knowledge['provenance']['production_enabled'] is not False:
        raise ValueError('Demo knowledge only')
    return {'knowledge_id': knowledge['knowledge_id'], 'version': knowledge['version'],
            'assessment_item': knowledge['assessment_item'], 'target_field': 'encryption_enabled',
            'evidence_types': [item['type'] for item in knowledge['evidence_types']],
            'knowledge_status': 'synthetic_demo_only'}


def build_messages(parsed, knowledge_packet):
    sources = build_source_map(parsed)
    evidence_text = '\n\n'.join(f"[{ref}]\n位置：{block['location']}\n内容：{block['content']}"
                                 for ref, block in sources.items())
    packet_text = json.dumps(knowledge_packet, ensure_ascii=False, indent=2)
    return [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': (
        '以下是从知识库检索得到的测评项及证据类型：\n\n' + packet_text + '\n\n'
        '上述知识仅用于理解抽取任务，不能作为数据库实际状态的证据。'
        '所有实际状态必须来自下面的项目材料。\n\n'
        '请从以下证据材料抽取事实：\n\n' + evidence_text)}], sources


def rag_extract(parsed, model, knowledge_packet):
    messages, sources = build_messages(parsed, knowledge_packet)
    inference = model.generate(messages)
    try:
        candidates = validate_response(inference['raw_output'], parsed, sources)
        status, error = 'PASS', None
    except SemanticContractError as exc:
        candidates, status, error = [], 'REVIEW_REQUIRED', str(exc)
    return {**inference, 'contract_status': status, 'contract_error': error, 'candidates': candidates}
