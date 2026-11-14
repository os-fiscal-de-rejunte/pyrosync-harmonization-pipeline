import os
from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row


@contextmanager
def consulta():
    dsn = os.environ.get("DATABASE_URL") or os.environ.get("BANCO")
    if not dsn:
        raise RuntimeError("Banco não configurado.")
    with psycopg.connect(
        dsn, connect_timeout=15, options="-c default_transaction_read_only=on", row_factory=dict_row
    ) as conn:
        with conn.cursor() as cur:
            cur.execute("SET LOCAL statement_timeout = '60s'")
        with conn.cursor(name="pyro_consulta") as cur:
            cur.itersize = 1000
            yield cur
