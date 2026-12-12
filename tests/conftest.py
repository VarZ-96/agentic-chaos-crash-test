"""Shared fixtures. `stack` runs the real services (chaos proxy, mock CRM, MCP server)."""
from __future__ import annotations

import itertools

import pytest

from study.services import Stack

_ids = itertools.count(1)


@pytest.fixture(scope="session")
def stack(tmp_path_factory):
    with Stack(tmp_path_factory.mktemp("stack")) as s:
        yield s


@pytest.fixture
def run_id():
    """A fresh run ID for each use (CRM databases and proxy runs are never reused)."""
    return lambda tag="t": f"{tag}-{next(_ids)}"
