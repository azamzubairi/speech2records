"""s2r — domain-agnostic speech-to-structured-record pipeline.

This package contains no domain knowledge. Record types, fields and vocabulary
are supplied at runtime by the schema file (``config/schema.yaml``). Nothing
under ``s2r`` may contain a record-type id, a field name, a prompt, or a
user-facing string: that one-way dependency is what makes the portability claim
checkable rather than merely asserted, and a test enforces it.
"""

__version__ = "0.1.0"
