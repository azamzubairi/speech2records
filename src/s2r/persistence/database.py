"""Schema-derived tables and validated writes.

Tables are created from declarations; nothing here is hand-written per record
type. Every row carries the domain name and version that produced it, so schema
drift stays explainable — a domain will be edited while records are being
written, and without a version stamp you cannot later say why March's rows have
a column April's do not.

Quantities are flattened into two columns, `<field>` and `<field>_unit`. A
`quantity` therefore keeps value and unit together everywhere it is spoken,
reasoned about and validated, and splits only at the storage boundary, for the
benefit of schemas that want the two separately.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import sqlite3
import threading
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any

from s2r.schema import (
    Domain,
    Entry,
    FieldDecl,
    MasterFieldDecl,
    MasterTableDecl,
    Quantity,
    RecordTypeDecl,
    Reference,
    fold,
    permitted_unit,
)

log = logging.getLogger(__name__)

# Decimals and quantity magnitudes are stored as TEXT, not NUMERIC.
#
# SQLite applies type affinity: a NUMERIC column silently converts the string
# "0.1" into the REAL 0.1, which is not exactly representable in binary floating
# point. For a pesticide concentration retained under EU Reg. (EC) No 1107/2009
# that is an unacceptable, invisible corruption — the value read back is not the
# value that was spoken. TEXT preserves the exact decimal.
#
# The cost is that numeric comparisons in SQL need an explicit CAST. That is a
# fair price for dosage figures that are exact by construction.
_SQL_TYPES: dict[str, str] = {
    "string": "TEXT",
    "integer": "INTEGER",
    "decimal": "TEXT",
    "date": "TEXT",
    "quantity": "TEXT",
    "enum": "TEXT",
    "string_list": "TEXT",
    "boolean": "INTEGER",
}

# Columns every table carries, whatever the domain declares.
_PROVENANCE = [
    ("_id", "TEXT PRIMARY KEY"),
    ("_session_id", "TEXT"),
    ("_capture_id", "TEXT"),
    ("_capture_ids", "TEXT"),
    ("_domain", "TEXT NOT NULL"),
    ("_domain_version", "TEXT NOT NULL"),
    ("_written_at", "TEXT NOT NULL"),
    ("_corrected", "TEXT"),
]
"""`_capture_id` is the recording that started the record; `_capture_ids` is
every recording that contributed to it, as a JSON array.

A record assembled over several turns has several recordings behind it, and the
answers given during clarification are exactly the ones worth going back to —
they are the evidence for what the speaker was asked and what they said. Keeping
only the first left them unreachable from the row they produced.

`_corrected` names the fields of the row whose value was entered by hand on
the confirmation screen rather than spoken, as a JSON array; empty when
every value came from speech. A typed value in a statutory record has to
stay distinguishable from a recognised one, and so must any measurement
taken over stored rows."""


def columns_for(decl: FieldDecl) -> list[tuple[str, str]]:
    """SQL columns a declared field maps to.

    A reference becomes the entry's row id, held to its list by a foreign key,
    and beside it the words that were spoken.
    """
    if decl.type == "quantity":
        return [(decl.name, "TEXT"), (f"{decl.name}_unit", "TEXT")]
    if decl.type == "reference":
        return [
            (decl.name, f'INTEGER REFERENCES "{decl.references}" ("_id")'),
            (f"{decl.name}_spoken", "TEXT"),
        ]
    return [(decl.name, _SQL_TYPES[decl.type])]


def table_columns(record_type: RecordTypeDecl) -> list[tuple[str, str]]:
    """Full column list for a record type, provenance first."""
    columns = list(_PROVENANCE)
    for decl in record_type.all_fields:
        columns.extend(columns_for(decl))
    return columns


def create_table_sql(record_type: RecordTypeDecl) -> str:
    columns = ",\n  ".join(
        f'"{name}" {sql_type}' for name, sql_type in table_columns(record_type)
    )
    return f'CREATE TABLE IF NOT EXISTS "{record_type.table_name}" (\n  {columns}\n)'


# Columns every master-data table carries. The database fills them in itself,
# because rows are typed in by hand rather than written by the pipeline.
_MASTER_BOOKKEEPING = [
    ("_id", "INTEGER PRIMARY KEY"),
    (
        "_created_at",
        "TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now', 'localtime'))",
    ),
]

_MASTER_LIST_TYPES = ("string_list", "decimal_list")


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _master_column_sql(decl: MasterFieldDecl) -> str:
    """Type and constraints of one master-data column.

    Nothing validates a hand-entered row before it reaches the table, so the
    declared rules are written into the table itself.
    """
    name = f'"{decl.name}"'
    if decl.type == "reference":
        parts = [f'INTEGER REFERENCES "{decl.references}" ("_id")']
    else:
        # Lists are JSON arrays in TEXT, as in the record tables.
        parts = [_SQL_TYPES.get(decl.type, "TEXT")]
    if decl.required:
        parts.append("NOT NULL")
    if decl.unique:
        parts.append("UNIQUE")
    if decl.default is not None:
        parts.append(f"DEFAULT {_sql_literal(decl.default)}")
    if decl.enum_values:
        permitted = ", ".join(_sql_literal(value) for value in decl.enum_values)
        parts.append(f"CHECK ({name} IN ({permitted}))")
    if decl.type in _MASTER_LIST_TYPES:
        parts.append(f"CHECK ({name} IS NULL OR json_valid({name}))")
    return " ".join(parts)


def master_columns(table: MasterTableDecl) -> list[tuple[str, str]]:
    """Full column list for a master-data table, bookkeeping first."""
    return [
        *_MASTER_BOOKKEEPING,
        *((decl.name, _master_column_sql(decl)) for decl in table.fields),
    ]


def create_master_table_sql(table: MasterTableDecl) -> str:
    columns = ",\n  ".join(
        f'"{name}" {definition}' for name, definition in master_columns(table)
    )
    return f'CREATE TABLE IF NOT EXISTS "{table.id}" (\n  {columns}\n)'


def encode_value(decl: FieldDecl, value: Any) -> dict[str, Any]:
    """Convert one field value into its column values."""
    if decl.type == "reference":
        if value is None:
            return {decl.name: None, f"{decl.name}_spoken": None}
        # A name that matched nothing never gets this far: the record model
        # refuses it at the write boundary. Validated again here regardless.
        reference = Reference.model_validate(value)
        return {decl.name: reference.id, f"{decl.name}_spoken": reference.spoken}
    if decl.type == "quantity":
        if value is None:
            return {decl.name: None, f"{decl.name}_unit": None}
        quantity = (
            value if isinstance(value, Quantity) else Quantity.model_validate(value)
        )
        unit = decl.canonical_unit(quantity.unit) or decl.unit
        if decl.units:
            # Stored in the declaration's spelling, however it was said.
            unit = permitted_unit(decl.units, unit) or unit
        # One written form for every number: 0.30, 0.3 and 3E-1 are all "0.3".
        number = format(quantity.value.normalize(), "f")
        return {decl.name: number, f"{decl.name}_unit": unit}
    if decl.type == "string_list":
        if value is None:
            return {decl.name: None}
        items = value if isinstance(value, list) else [value]
        return {decl.name: json.dumps(items, ensure_ascii=False)}
    if decl.type == "date":
        if isinstance(value, dt.date):
            return {decl.name: value.isoformat()}
        return {decl.name: value}
    if decl.type == "decimal" and isinstance(value, Decimal):
        return {decl.name: str(value)}
    return {decl.name: value}


class Database:
    """SQLite store whose schema comes from the domain."""

    def __init__(self, path: Path, domain: Domain) -> None:
        self.path = Path(path)
        self.domain = domain
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # The web UI calls in from worker threads; one connection, serialised.
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        # SQLite declares foreign keys but checks them only on a connection
        # that asks: without this, a record could point at a deleted entry.
        self._connection.execute("PRAGMA foreign_keys = ON")
        self.migrate()

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def migrate(self) -> None:
        """Create missing tables and add columns a domain has gained.

        Columns are only ever added, never dropped or retyped: existing rows
        were written under an older declaration and must stay readable.
        Master-data tables are created when missing and otherwise left alone.
        """
        with self._lock:
            cursor = self._connection.cursor()
            for record_type in self.domain.record_types:
                cursor.execute(create_table_sql(record_type))
                existing = {
                    row["name"]
                    for row in cursor.execute(
                        f'PRAGMA table_info("{record_type.table_name}")'
                    )
                }
                for name, sql_type in table_columns(record_type):
                    if name not in existing:
                        log.info(
                            "Adding column %s.%s (%s)",
                            record_type.table_name,
                            name,
                            sql_type,
                        )
                        cursor.execute(
                            f'ALTER TABLE "{record_type.table_name}" '
                            f'ADD COLUMN "{name}" {sql_type}'
                        )
            for table in self.domain.master_data:
                cursor.execute(create_master_table_sql(table))
                existing = {
                    row["name"]
                    for row in cursor.execute(f'PRAGMA table_info("{table.id}")')
                }
                missing = [
                    name for name, _ in master_columns(table) if name not in existing
                ]
                if missing:
                    # A constrained column cannot be added to a table that
                    # already holds rows, so this is reported, not repaired.
                    log.warning(
                        "Master-data table %s lacks declared column(s) %s; "
                        "it was created under an older declaration",
                        table.id,
                        ", ".join(missing),
                    )
            self._connection.commit()

    def insert_rows(
        self,
        record_type: RecordTypeDecl,
        rows: list[dict[str, Any]],
        *,
        session_id: str | None = None,
        capture_ids: list[str] | None = None,
        corrected: list[list[str]] | None = None,
    ) -> list[str]:
        """Write validated rows. Returns the generated row ids.

        `capture_ids` is every recording behind the record; the first of them,
        the one that started it, is also stored as `_capture_id`. `corrected`
        holds, row by row, the fields entered by hand.
        """
        if not rows:
            return []

        contributing = list(capture_ids or [])
        first = contributing[0] if contributing else None

        written_at = dt.datetime.now().isoformat(timespec="seconds")
        by_name = {decl.name: decl for decl in record_type.all_fields}
        prepared: list[dict[str, Any]] = []
        row_ids: list[str] = []

        for index, row in enumerate(rows):
            row_id = str(uuid.uuid4())
            by_hand = corrected[index] if corrected else []
            row_ids.append(row_id)
            encoded: dict[str, Any] = {
                "_id": row_id,
                "_session_id": session_id,
                "_capture_id": first,
                "_capture_ids": json.dumps(contributing) if contributing else None,
                "_domain": self.domain.name,
                "_domain_version": self.domain.version,
                "_written_at": written_at,
                "_corrected": json.dumps(by_hand) if by_hand else None,
            }
            for name, value in row.items():
                decl = by_name.get(name)
                if decl is None:
                    # The last point at which a field-name mismatch between the
                    # generated model and the declaration could be noticed.
                    # Dropping it is right; dropping it silently is not.
                    log.warning(
                        "Discarding %r: not declared on record type %s",
                        name,
                        record_type.id,
                    )
                    continue
                encoded.update(encode_value(decl, value))
            prepared.append(encoded)

        columns = [name for name, _ in table_columns(record_type)]
        placeholders = ", ".join(f":{name}" for name in columns)
        quoted = ", ".join(f'"{name}"' for name in columns)
        statement = (
            f'INSERT INTO "{record_type.table_name}" ({quoted}) VALUES ({placeholders})'
        )

        with self._lock:
            self._connection.executemany(
                statement,
                [{name: row.get(name) for name in columns} for row in prepared],
            )
            self._connection.commit()
        log.info("Wrote %d row(s) to %s", len(prepared), record_type.table_name)
        return row_ids

    def fetch_all(self, record_type: RecordTypeDecl) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                f'SELECT * FROM "{record_type.table_name}" ORDER BY "_written_at" DESC'
            )
            return [dict(row) for row in rows]

    def entries(self, table_id: str) -> list[Entry]:
        """The rows of a master-data table, as speech can name them.

        Read on every call, not cached: rows are entered by hand, and one added
        while the system runs must be found at once.
        """
        table = self.domain.master_table(table_id)
        label = table.label_field
        if label is None:
            return []
        matched = table.matched_fields
        columns = ", ".join(f'"{decl.name}"' for decl in matched)
        with self._lock:
            rows = self._connection.execute(
                f'SELECT "_id", {columns} FROM "{table.id}" ORDER BY "_id"'
            ).fetchall()
        entries: list[Entry] = []
        for row in rows:
            forms: list[str] = []
            for decl in matched:
                forms.extend(_names_in(row[decl.name], decl, table.id))
            entries.append(
                Entry(
                    id=int(row["_id"]),
                    name=str(row[label.name]),
                    forms=tuple(dict.fromkeys(fold(name) for name in forms if name)),
                )
            )
        return entries

    def count(self, record_type: RecordTypeDecl) -> int:
        with self._lock:
            row = self._connection.execute(
                f'SELECT COUNT(*) AS n FROM "{record_type.table_name}"'
            ).fetchone()
        return int(row["n"])


def _names_in(cell: Any, decl: MasterFieldDecl, table_id: str) -> list[str]:
    """The names one cell holds: a name, or for a list column a JSON array.

    The cell was typed in by hand, so a list column that does not hold a list
    is reported in the log and contributes no names.
    """
    if cell is None:
        return []
    if decl.type != "string_list":
        return [str(cell)]
    try:
        names = json.loads(cell)
    except (TypeError, json.JSONDecodeError):
        names = None
    if not isinstance(names, list):
        log.warning(
            "%s.%s is not a JSON list of names: %.80s", table_id, decl.name, cell
        )
        return []
    return [str(name) for name in names if name is not None]
