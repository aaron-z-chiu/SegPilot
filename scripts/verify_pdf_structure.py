"""Audit final PDF fonts/vector assets using pypdf from the authoring runtime.

This optional document tool is separate from the pinned PyTorch environment.
Visual inspection is recorded separately; text extraction cannot replace it.
"""
import hashlib
import json
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resources_audit(reader):
    fonts = {}
    images = 0
    visited = set()

    def walk(resources):
        nonlocal images
        resources = resources.get_object()
        for reference in resources.get('/Font', {}).values():
            font = reference.get_object()
            children = font.get('/DescendantFonts', [font])
            embedded = True
            for child in children:
                child = child.get_object()
                descriptor = child.get('/FontDescriptor', {}).get_object() if child.get('/FontDescriptor') else {}
                embedded &= (any(k in descriptor for k in ('/FontFile', '/FontFile2', '/FontFile3'))
                             or (child.get('/Subtype') == '/Type3' and bool(child.get('/CharProcs'))))
            name = str(font.get('/BaseFont', '/Type3'))
            fonts[name] = {'embedded': bool(embedded), 'subtype': str(font.get('/Subtype'))}
        for reference in resources.get('/XObject', {}).values():
            obj = reference.get_object()
            identity = (getattr(reference, 'idnum', None), getattr(reference, 'generation', None))
            if identity in visited:
                continue
            visited.add(identity)
            if obj.get('/Subtype') == '/Image':
                images += 1
            elif obj.get('/Resources'):
                walk(obj['/Resources'])

    for page in reader.pages:
        walk(page['/Resources'])
    return fonts, images


def main():
    pdf = ROOT / 'Report/main.pdf'
    reader = PdfReader(pdf)
    fonts, images = resources_audit(reader)
    assert fonts and all(f['embedded'] for f in fonts.values()), fonts
    assert any('NimbusRom' in name or 'Times' in name for name in fonts)
    page_text = [page.extract_text() for page in reader.pages]
    assert all('\ufffd' not in text for text in page_text)
    assert all(len(text.strip()) > 40 for text in page_text)
    vector_names = ['framework', 'supervised_convergence', 'core_validation_curves',
                    'pseudo_coverage_confidence', 'core_teacher', 'label_efficiency_test',
                    'confidence_ablations', 'principal_test_seeds', 'ablation_teacher']
    vectors = {}
    for name in vector_names:
        asset = ROOT / 'Report/figures' / (name + '.pdf')
        _, count = resources_audit(PdfReader(asset))
        assert count == 0, f'Raster chart: {asset}'
        vectors[name] = {'sha256': sha(asset), 'image_xobjects': count}
    output = ROOT / 'experiments/research_completion_20261104/pdf-structure-verification.json'
    output.write_text(json.dumps({'status': 'passed', 'report_pdf_sha256': sha(pdf),
        'pages': len(reader.pages), 'fonts': fonts, 'all_fonts_embedded': True,
        'times_compatible_main_font': True, 'replacement_glyphs': 0,
        'vector_charts': vectors, 'qualitative_images_expected': images,
        'page_text_characters': [len(t) for t in page_text]}, indent=2), encoding='utf-8')
    print(f'PDF structure passed: {len(reader.pages)} pages, {len(fonts)} embedded fonts, nine vector charts')


if __name__ == '__main__':
    main()
