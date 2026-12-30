from __future__ import annotations
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def verify_inputs(data_dir, dataset):
    expected = json.loads((ROOT / 'configs/expected_input_sha256.json').read_text())[dataset]
    result = {}
    for name, digest in expected.items():
        path = Path(data_dir) / name
        if not path.is_file():
            raise FileNotFoundError(f'Missing manuscript input: {path}')
        actual = sha256(path)
        if actual != digest:
            raise ValueError(f'Input differs from archived manuscript version: {name}. Stop and verify the data version.')
        result[name] = actual
    return result

def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')

def clean_audit(value):
    if isinstance(value, dict):
        return {k: clean_audit(v) for k, v in value.items() if k != 'data_dir'}
    if isinstance(value, list):
        return [clean_audit(v) for v in value]
    return value

def make_zip(folder):
    folder = Path(folder).resolve()
    target = folder.with_suffix('.zip')
    if target.exists():
        raise FileExistsError(target)
    with zipfile.ZipFile(target, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(folder.rglob('*')):
            if path.is_file():
                archive.write(path, str(Path(folder.name) / path.relative_to(folder)))
    return target

def write_checksums(folder):
    folder = Path(folder)
    entries = [f'{sha256(p)}  {p.relative_to(folder).as_posix()}'
               for p in sorted(folder.rglob('*')) if p.is_file() and p.name != 'SHA256SUMS.txt']
    (folder / 'SHA256SUMS.txt').write_text('\n'.join(entries) + '\n', encoding='utf-8')
