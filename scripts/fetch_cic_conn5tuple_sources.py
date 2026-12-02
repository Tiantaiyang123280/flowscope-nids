"""Acquire the fixed public materials required by the connection-grouped benchmark."""

import hashlib
import json
from pathlib import Path
import zipfile

import requests


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fetch(item):
    destination = ROOT / item['path']
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.exists():
        if digest(destination) != item['sha256']:
            raise ValueError(f'Existing file hash mismatch at {destination.relative_to(ROOT)}')
        return destination
    temporary = destination.with_suffix('.download')
    with requests.get(item['url'], stream=True, timeout=(25,120)) as response:
        response.raise_for_status()
        with temporary.open('wb') as stream:
            for block in response.iter_content(1024*1024):
                stream.write(block)
    if digest(temporary) != item['sha256']:
        raise ValueError(f'Download hash mismatch for {destination.name}')
    temporary.replace(destination)
    return destination


def main():
    sources = json.loads((ROOT/'research/published/benchmark-sources.json').read_text(encoding='utf-8'))
    fetch(sources['vendor'])
    author = sources['author']
    archive = fetch(author)
    with zipfile.ZipFile(archive) as package:
        files = [entry.split('/',1)[-1] for entry in package.namelist() if not entry.endswith('/')]
    record = dict(repo=author['repository'], commit=author['commit'], url=author['url'], sha256=author['sha256'], files=files)
    (archive.parent/'manifest.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print('Verified public data and author source assets')


if __name__ == '__main__':
    main()
