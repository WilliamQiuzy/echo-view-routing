"""The checkpoint download: only the recorded file is ever put in place. No network is used."""
import importlib.util
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'fetch_fastsam.py'
spec = importlib.util.spec_from_file_location('fetch_fastsam', SCRIPT)
fetcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetcher)


def as_the_recorded_file(monkeypatch, content: bytes):
    """Make ``content`` count as the recorded checkpoint, so that the logic runs without the 24 MB file."""
    monkeypatch.setattr(fetcher, 'SIZE', len(content))
    monkeypatch.setattr(fetcher, 'SHA256', __import__('hashlib').sha256(content).hexdigest())


def writes(content: bytes):
    def download(_url, destination):
        Path(destination).write_bytes(content)
    return download


def test_the_recorded_checksum_is_the_one_the_pipeline_checks():
    config = yaml.safe_load((SCRIPT.parents[1] / 'configs' / 'ev9v_oct16.yaml').read_text())
    assert config['checkpoint_sha256'] == fetcher.SHA256
    assert Path(config['checkpoint']).name == 'FastSAM-s.pt'


def test_a_matching_download_is_put_in_place(tmp_path, monkeypatch):
    as_the_recorded_file(monkeypatch, b'model bytes')
    target = tmp_path / 'FastSAM-s.pt'
    assert fetcher.fetch(target, writes(b'model bytes')) == 'downloaded'
    assert target.read_bytes() == b'model bytes'
    assert not (tmp_path / 'FastSAM-s.pt.partial').exists()
    assert fetcher.fetch(target, writes(b'never called')) == 'already there'


def test_another_file_is_refused_and_leaves_nothing(tmp_path, monkeypatch):
    as_the_recorded_file(monkeypatch, b'model bytes')
    target = tmp_path / 'FastSAM-s.pt'
    with pytest.raises(ValueError, match='not the recorded'):
        fetcher.fetch(target, writes(b'other bytes'))
    assert list(tmp_path.iterdir()) == []


def test_an_existing_other_file_is_not_overwritten(tmp_path, monkeypatch):
    as_the_recorded_file(monkeypatch, b'model bytes')
    target = tmp_path / 'FastSAM-s.pt'
    target.write_bytes(b'something else')
    with pytest.raises(ValueError, match='move it away'):
        fetcher.fetch(target, writes(b'model bytes'))
    assert target.read_bytes() == b'something else'


def test_a_failed_download_leaves_nothing(tmp_path, monkeypatch):
    as_the_recorded_file(monkeypatch, b'model bytes')

    def broken(_url, destination):
        Path(destination).write_bytes(b'half')
        raise OSError('connection lost')
    with pytest.raises(OSError):
        fetcher.fetch(tmp_path / 'FastSAM-s.pt', broken)
    assert list(tmp_path.iterdir()) == []


def test_the_download_copies_the_response_and_passes_a_time_limit(tmp_path, monkeypatch):
    import io
    seen = {}

    def opened(url, timeout):
        seen.update(url=url, timeout=timeout)
        return io.BytesIO(b'model bytes')
    monkeypatch.setattr(fetcher.urllib.request, 'urlopen', opened)
    fetcher.download_to(fetcher.URL, str(tmp_path / 'file'))
    assert (tmp_path / 'file').read_bytes() == b'model bytes'
    assert seen['url'] == fetcher.URL and seen['timeout'] > 0
