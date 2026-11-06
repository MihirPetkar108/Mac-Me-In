"""Resolve per-user biometric data storage without any network dependency."""

import os
from pathlib import Path
import sys


def local_data_directory(engine_root):
    configured = os.environ.get("MAC_ME_DATA_DIR")
    if configured:
        return Path(configured).expanduser()
    return Path(engine_root) / "data"


def engine_resource_directory(source_root):
    """Return the source tree during development or PyInstaller's bundled root."""
    frozen_root = getattr(sys, "_MEIPASS", None)
    return Path(frozen_root) if frozen_root else Path(source_root)
