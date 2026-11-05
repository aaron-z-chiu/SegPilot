"""Package source, report and compact evidence without datasets or weights."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    assert output.is_relative_to(ROOT), 'Write the package inside the project'
    if output.exists():
        raise FileExistsError(output)
    quality = json.loads((ROOT/'experiments/research_completion_20261104/report-final-quality-verification.json').read_text())
    assert quality['status'] == 'passed' and sha(ROOT/'Report/main.pdf') == quality['report_pdf_sha256']
    files = []
    source_dirs = ('src', 'scripts', 'tests', 'configs', 'docs', 'Report')
    excluded = {'.pyc', '.aux', '.bbl', '.blg', '.brf', '.log', '.out', '.synctex'}
    for directory in source_dirs:
        files += [p for p in (ROOT/directory).rglob('*') if p.is_file()
                  and '__pycache__' not in p.parts and p.suffix not in excluded]
    for directory in ('experiments', 'results', 'figures'):
        files += [p for p in (ROOT/directory).rglob('*') if p.is_file()
                  and p.suffix in {'.json', '.yaml', '.yml', '.xml', '.csv', '.log', '.zip'}
                  and not any(part.startswith('report-final-preview') for part in p.parts)]
    files += [ROOT/name for name in ('.gitignore', 'AGENTS.md', 'README.md', 'PROGRESS.md',
              'CONTINUE.md', 'SUBMISSION_CHECKLIST.md', 'execution_state.json', 'requirements.txt',
              'requirements-lock.txt', 'pytest.ini', 'data/splits/pets_split2026_labels42.json')]
    files = sorted(set(files))
    manifest = {p.relative_to(ROOT).as_posix(): sha(p) for p in files}
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, file.relative_to(ROOT).as_posix())
        archive.writestr('SUBMISSION_MANIFEST.json', json.dumps(manifest, indent=2))
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        for name, expected in manifest.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == expected
        assert archive.read('Report/main.pdf') == (ROOT/'Report/main.pdf').read_bytes()
        assert not any(name.endswith(('.pt', '.pth', '.npz')) for name in archive.namelist())
    proof = {'status': 'passed', 'archive': str(output), 'sha256': sha(output),
             'files_verified': len(files), 'bytes': output.stat().st_size,
             'report_pdf_sha256': quality['report_pdf_sha256'],
             'excluded': ['datasets', 'weights', 'environments', 'compilers', 'diagnostic caches', 'TeX intermediates'],
             'note': 'Course-specific delivery rules and authorship require student review.'}
    (output.parent/'package-verification.json').write_text(json.dumps(proof, indent=2), encoding='utf-8')
    print(json.dumps(proof, indent=2))


if __name__ == '__main__':
    main()
