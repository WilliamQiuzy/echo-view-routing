#!/usr/bin/env python3
"""Fetch the FastSAM-s checkpoint that the hybrid method was run with, and check it.

  python scripts/fetch_fastsam.py [--to FastSAM-s.pt]

The pipeline never downloads a model by itself and refuses a checkpoint whose SHA-256 differs from the one recorded in
``configs/ev9v_oct16.yaml``. This script is the one explicit download: it takes the file from the Ultralytics assets
release, compares its SHA-256 with the recorded value and only then puts it in place. The checkpoint is Ultralytics'
(AGPL-3.0) and is not part of this repository.
"""
import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

URL = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-s.pt'
SHA256 = 'c9f78716a81c7aff0d608ccc73e1b82ab3aaad86005049f6a92106a0be6d0844'
SIZE = 23_851_578


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def is_the_checkpoint(path: Path) -> bool:
    return path.is_file() and path.stat().st_size == SIZE and sha256(path) == SHA256


def download_to(url: str, destination: str, timeout: float = 60.0) -> None:
    """The file behind ``url`` written to ``destination``; a silent server ends the wait after ``timeout`` seconds."""
    with urllib.request.urlopen(url, timeout=timeout) as response, open(destination, 'wb') as stream:
        shutil.copyfileobj(response, stream)


def fetch(target: Path, download=download_to) -> str:
    """Put the checked checkpoint at ``target``. Returns 'already there' or 'downloaded'; raises when the file is not it."""
    target = Path(target)
    if target.exists():
        if is_the_checkpoint(target):
            return 'already there'
        raise ValueError(f'{target} exists and is not the recorded FastSAM-s checkpoint; move it away first')
    partial = target.with_name(target.name + '.partial')
    try:
        download(URL, str(partial))
        if not is_the_checkpoint(partial):
            raise ValueError('the downloaded file is not the recorded FastSAM-s checkpoint (size or SHA-256 differs)')
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return 'downloaded'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--to', type=Path, default=Path(__file__).resolve().parents[1] / 'FastSAM-s.pt')
    args = parser.parse_args()
    try:
        print(f'{args.to}: {fetch(args.to)}, SHA-256 {SHA256}')
    except (OSError, ValueError) as error:
        print(f'error: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
