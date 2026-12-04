"""P12-02A: trusted parser-to-review adapter, synthetic E01 PoC only."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from src.evidence_pipeline import EvidencePipeline
from src.structured_evidence_extractor import StructuredEvidenceExtractor
from src.text_evidence_extractor import TextEvidenceExtractor
from src.safe_review import build_review, ReviewError


def prepare_review_batch(project_id, parsed_documents, raw_files, allowed_objects,
                         batch_id, semantic_extract=None):
    """semantic_extract(parsed) -> P11 contract dict; None disables model.
    Only DOCX model extraction is enabled in this version. Model failures are
    recorded, not converted into facts. Rules and raw input failures fail closed.
    This function does not approve anything. Caller must invalidate previous
    decisions and results before replacing a batch or re-running extraction.
    """
    if semantic_extract is not None and not callable(semantic_extract):
        raise ReviewError('Invalid semantic extractor')
    if not isinstance(parsed_documents, list):
        raise ReviewError('Invalid parsed documents')
    # Validate the entire parsed/raw inventory before running any extraction.
    entries = [{'parsed': deepcopy(d), 'rule_candidates': [], 'model_candidates': []}
               for d in parsed_documents]
    inventory = list(allowed_objects)
    build_review(project_id, entries, raw_files, inventory, batch_id)
    pipeline = EvidencePipeline(project_id)
    structured = StructuredEvidenceExtractor()
    text = TextEvidenceExtractor()
    diagnostics = []
    for entry in entries:
        parsed = entry['parsed']
        did = parsed['document_id']
        raw = raw_files[did]
        name = parsed['filename']
        if Path(name).name != name or name in ('', '.', '..'):
            raise ReviewError('Invalid source filename')
        if parsed['parse_status'] == 'REVIEW_REQUIRED':
            diagnostics.append({'document_id': did, 'status': 'PARSE_REVIEW_REQUIRED'})
            continue
        # Existing pipeline checks the byte fingerprint on disk.
        with TemporaryDirectory() as temp:
            (Path(temp) / name).write_bytes(raw['data'])
            rules = pipeline.extract(deepcopy(parsed), temp)
        if parsed['file_type'] == 'xlsx':
            rules += structured.extract(deepcopy(parsed))
        elif parsed['file_type'] == 'docx':
            rules += text.extract(deepcopy(parsed))
        entry['rule_candidates'] = rules
        one_raw = {did: raw}
        # Never hide a rule or raw integrity failure behind a model exception.
        build_review(project_id, [entry], one_raw, inventory, batch_id)
        if semantic_extract is None or parsed['file_type'] != 'docx':
            diagnostics.append({'document_id': did, 'status': 'MODEL_DISABLED' if semantic_extract is None else 'MODEL_FORMAT_NOT_ENABLED'})
            continue
        diagnostic = {'document_id': did, 'status': 'MODEL_REVIEW_REQUIRED'}
        try:
            output = semantic_extract(deepcopy(parsed))
            if not isinstance(output, dict):
                raise ReviewError('Invalid model result container')
            diagnostic['raw_output'] = output.get('raw_output')
            diagnostic['contract_status'] = output.get('contract_status')
            diagnostic['contract_error'] = output.get('contract_error')
            if output.get('contract_status') != 'PASS':
                raise ReviewError('Model output contract not passed')
            candidates = output.get('candidates')
            if not isinstance(candidates, list):
                raise ReviewError('Invalid model candidate list')
            trial = dict(entry, model_candidates=deepcopy(candidates))
            build_review(project_id, [trial], one_raw, inventory, batch_id)
            entry['model_candidates'] = trial['model_candidates']
            diagnostic['status'] = 'MODEL_CANDIDATES_PENDING' if candidates else 'MODEL_NO_CANDIDATES'
        except Exception as error:
            entry['model_candidates'] = []
            diagnostic['error_type'] = type(error).__name__
            diagnostic['error'] = str(error)[:4000]
        diagnostics.append(diagnostic)
    view = build_review(project_id, entries, raw_files, inventory, batch_id)
    return {'documents': entries, 'review_view': view, 'diagnostics': diagnostics,
            'verified_facts': [], 'automatic_approval': False, 'production_enabled': False}
