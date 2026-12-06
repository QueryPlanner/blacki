"""Safety and validation layer for declarative database identifiers and types."""

from __future__ import annotations

import re
import unicodedata

IDENTIFIER_REGEX = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
ALLOWED_TYPES = {"TEXT", "INTEGER", "REAL", "BLOB"}
RESERVED_KEYWORDS = {
    "SELECT",
    "DROP",
    "ALTER",
    "DELETE",
    "INSERT",
    "PRAGMA",
    "CREATE",
    "TABLE",
    "INDEX",
    "UPDATE",
    "WHERE",
    "AND",
    "OR",
    "JOIN",
    "FROM",
    "LIMIT",
    "ORDER",
    "BY",
    "IN",
    "IS",
    "NULL",
    "NOT",
    "PRIMARY",
    "KEY",
    "FOREIGN",
    "REFERENCES",
    "DEFAULT",
    "CHECK",
    "COLLATE",
    "UNIQUE",
    "EXISTS",
    "INTO",
    "VALUES",
    "SET",
    "ON",
}
MAX_SCHEMA_METADATA_LENGTH = 500


def validate_identifier(name: str) -> None:
    """Validate a table, column, or template name."""
    if not name:
        raise ValueError("Identifier cannot be empty")
    if len(name) > 64:
        raise ValueError(f"Identifier '{name}' exceeds maximum length of 64 characters")
    if not IDENTIFIER_REGEX.match(name):
        raise ValueError(
            f"Identifier '{name}' is invalid. "
            "Must start with a letter or underscore and "
            "contain only alphanumeric characters and underscores."
        )
    if name.upper() in RESERVED_KEYWORDS:
        raise ValueError(
            f"Identifier '{name}' is a reserved SQL keyword and cannot be used"
        )


def validate_column_type(col_type: str) -> None:
    """Validate that the column type is in the strict allowlist."""
    if col_type.strip().upper() not in ALLOWED_TYPES:
        raise ValueError(
            f"Type '{col_type}' is not allowed. "
            f"Must be one of: {', '.join(sorted(ALLOWED_TYPES))}"
        )


def sanitize_schema_metadata(value: object) -> str:
    """Normalize and length-bound user-controlled schema display metadata."""
    normalized = unicodedata.normalize("NFKC", str(value))
    printable = "".join(
        char for char in normalized if ord(char) >= 32 or char in "\n\t"
    )
    return printable[:MAX_SCHEMA_METADATA_LENGTH]
