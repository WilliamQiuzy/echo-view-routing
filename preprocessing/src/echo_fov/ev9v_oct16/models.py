"""Atomic persistence and status policy shared by the stages."""
import hashlib
import json
import os
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def should_run(status, *, resume=False, force=False, retry_failed=False, valid=False):
    if force:
        return True
    if retry_failed:
        return status in {'failed', 'blocked', 'running'} or (status == 'complete' and not valid)
    if status == 'complete':
        if resume:
            return not valid
        raise ValueError('Existing completed result: use --resume or --force')
    return True
