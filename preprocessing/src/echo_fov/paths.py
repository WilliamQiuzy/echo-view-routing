"""Where the data and the outputs lie. No location of any machine is built in: each one comes from an environment
variable or, without it, from a folder under the working directory.

  EV9V_ROOT              the EV9V dataset (folders ``Images/<recording>/*.jpg`` and ``raw/``); default ``data/ev9v``
  CAMUS_ROOT             ``CAMUS_public`` of the CAMUS dataset; default ``data/camus/CAMUS_public``
  ECHONET_DYNAMIC_ROOT   ``EchoNet-Dynamic`` (``Videos/`` and ``FileList.csv``); default ``data/echonet/dynamic/EchoNet-Dynamic``
  ECHO_FOV_ARTIFACTS     where the experiment runners write; default ``artifacts``
"""
import os
from pathlib import Path


def _root(variable: str, default: str) -> Path:
    return Path(os.environ.get(variable) or default).expanduser()


def ev9v_root() -> Path:
    return _root('EV9V_ROOT', 'data/ev9v')


def camus_root() -> Path:
    return _root('CAMUS_ROOT', 'data/camus/CAMUS_public')


def echonet_dynamic_root() -> Path:
    return _root('ECHONET_DYNAMIC_ROOT', 'data/echonet/dynamic/EchoNet-Dynamic')


def artifacts_root() -> Path:
    return _root('ECHO_FOV_ARTIFACTS', 'artifacts')
