"""Load the sample lists (master data) into a new records database.

    uv run python scripts/load_sample_lists.py

A new database starts with empty lists, and with empty lists no record can be
completed, because every place and product has to match an entry. This creates
the database the settings point to (`data/records.db` by default) with the
entries of `data/seed/master-data.yaml`. It changes nothing if that file exists.
"""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

from s2r.config import load_settings
from s2r.schema import load_domain

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from run_eval import _template_database

log = logging.getLogger("load_sample_lists")


def main() -> int:
    """Create the database holding the sample lists; 1 if it already exists."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = load_settings()
    target = settings.database_path
    if target.exists():
        log.error("%s already exists; nothing changed. Move it away first.", target)
        return 1
    target.parent.mkdir(parents=True, exist_ok=True)
    domain = load_domain(settings.paths.schema_file)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        _template_database(Path(scratch), domain).rename(target)
    log.info("Sample lists loaded into %s", target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
