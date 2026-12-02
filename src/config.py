"""Configuration shared by the pipeline and the dashboard."""
import os
from pathlib import Path

import yaml

from src.db import ROOT

DEFAULT_CONFIG = ROOT / "config" / "config.yaml"


def settings(path=None):
    config_path = Path(path or os.environ.get("OLIST_CONFIG") or DEFAULT_CONFIG)
    with config_path.open(encoding="utf-8-sig") as file:
        return yaml.safe_load(file)


def project_path(value):
    return ROOT / Path(value)
