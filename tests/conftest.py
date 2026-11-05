"""Shared test configuration."""

from __future__ import annotations

import pytest


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    """Run async tests on asyncio only; trio is not a dependency."""
    return "asyncio"
