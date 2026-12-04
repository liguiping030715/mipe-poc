"""Regression checks for dimensionless XLSX uploads using the real new fixture."""
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.document_parser import DocumentParser, DocumentParseError
from src.evidence_pipeline import EvidencePipeline

fixture = ROOT / 'outputs/new_material_20261202/new_database_config.xlsx'
parser = DocumentParser()
doc = parser.parse(fixture, 'PROJECT-DEMO-001', 'UPLOAD-001')
assert doc['block_count'] == 13
candidates = EvidencePipeline('PROJECT-DEMO-001').extract(doc, fixture.parent)
states = {c['object_id']: c['value'] for c in candidates if c['field'] == 'encryption_enabled'}
assert states == {'DB-01': True, 'DB-02': False, 'DB-03': False, 'DB-04': True}
assert all(type(c['value']) is bool for c in candidates if c['field'] == 'encryption_enabled')
assert len(candidates) == 6
assert next(c for c in candidates if c['object_id']=='DB-04' and c['field']=='algorithm_name')['value'] == 'AES'
baseline = parser.parse(ROOT/'evidence/demo_documents/database_config.xlsx', 'PROJECT-DEMO-001', 'BASELINE')
assert baseline['block_count'] == 15
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)/'oversized_sparse.xlsx'
    with zipfile.ZipFile(fixture) as source, zipfile.ZipFile(path, 'w') as target:
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename == 'xl/worksheets/sheet1.xml':
                data = data.replace(b'r="5"', b'r="20001"').replace(b'r="A5"', b'r="A20001"').replace(b'r="B5"', b'r="B20001"').replace(b'r="C5"', b'r="C20001"')
            target.writestr(item, data)
    try:
        parser.parse(path, 'PROJECT-DEMO-001', 'SPARSE')
    except DocumentParseError as error:
        assert str(error) == 'Worksheet too large', str(error)
    else:
        raise AssertionError('Size bound was bypassed')
out = ROOT/'results/new_material_20261202'
out.mkdir(exist_ok=True)
(out/'parsed_document.json').write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
(out/'candidates.json').write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'new_blocks':doc['block_count'],'new_candidates':len(candidates),'states':states,'baseline_blocks':baseline['block_count'],'sparse_limit':'PASS','status':'PASS'},ensure_ascii=False))
