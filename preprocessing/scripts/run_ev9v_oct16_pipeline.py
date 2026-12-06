#!/usr/bin/env python3
"""Explicit entry point; importing does not execute the pipeline."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

if __name__ == '__main__':
    from echo_fov.ev9v_oct16.pipeline import main
    raise SystemExit(main())
