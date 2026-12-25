"""Temporary pytest plugin for obtaining exact collected node IDs."""
import json
import os
from pathlib import Path


def pytest_collection_finish(session):
    Path(os.environ["FLINT_DISCOVERY_REPORT"]).write_text(
        json.dumps([item.nodeid for item in session.items]), encoding="utf-8"
    )
