"""Link behavior uses tiny synthetic byte files, never dataset media."""
from pathlib import Path
import pytest
from echo_fov.ev9v_oct16.review import reference_video
from echo_fov.ev9v_oct16.review import fit_panel_image
import numpy as np


def test_square_qc_preview_keeps_aspect_ratio():
    preview=np.full((224,224,3),255,np.uint8)
    panel=fit_panel_image(preview)
    y,x=np.nonzero(panel[...,0])
    assert panel.shape==(240,320,3)
    assert x.max()-x.min()+1==y.max()-y.min()+1==240
    assert not panel[:,:40].any() and not panel[:,280:].any()


def test_hardlink_preserves_primary(tmp_path):
    source=tmp_path/'primary.mp4'; source.write_bytes(b'synthetic placeholder')
    destination=tmp_path/'review/video.mp4'
    assert reference_video(source,destination)=='hardlink'
    assert source.stat().st_ino==destination.stat().st_ino
    assert source.read_bytes()==b'synthetic placeholder'


def test_symlink_fallback(monkeypatch,tmp_path):
    def reject(*args): raise OSError('cross device')
    monkeypatch.setattr('echo_fov.ev9v_oct16.review.os.link',reject)
    source=tmp_path/'primary'; source.write_bytes(b'x')
    destination=tmp_path/'review/ref'
    assert reference_video(source,destination)=='symlink'
    assert destination.resolve()==source


def test_copy_is_opt_in(monkeypatch,tmp_path):
    def reject(*args,**kwargs): raise OSError('unavailable')
    monkeypatch.setattr('echo_fov.ev9v_oct16.review.os.link',reject)
    monkeypatch.setattr(Path,'symlink_to',reject)
    source=tmp_path/'primary'; source.write_bytes(b'x')
    destination=tmp_path/'review/ref'
    with pytest.raises(OSError): reference_video(source,destination)
    assert reference_video(source,destination,copy_fallback=True)=='copy'
    assert destination.read_bytes()==b'x'
    assert destination.stat().st_ino!=source.stat().st_ino
