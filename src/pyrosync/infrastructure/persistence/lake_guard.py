from __future__ import annotations

import hashlib
import json
from pathlib import Path

from psycopg.conninfo import conninfo_to_dict

from pyrosync.domain.exceptions import ConfigurationError

MARKER = ".pyrosync-hidratado.json"


def database_id(dsn: str) -> str:
    info = conninfo_to_dict(dsn)
    identity = "|".join(info.get(key, "") for key in ("host", "port", "dbname"))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def validate_lake(path: Path, dsn: str) -> None:
    try:
        marker = json.loads((path / MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigurationError("Lakehouse nao hidratado; sincronizacao cancelada") from exc
    if marker.get("version") != 1 or marker.get("database_id") != database_id(dsn):
        raise ConfigurationError("Lakehouse pertence a outro banco; sincronizacao cancelada")
