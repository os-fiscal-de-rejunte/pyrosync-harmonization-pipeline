import json
import sys
from decimal import Decimal

import pyarrow as pa
import pytest

from backend.executar import run_process
from backend.hidratacao import _arrow_rows
from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.infrastructure.http.resilient_client import safe_url
from pyrosync.infrastructure.persistence.lake_guard import MARKER, database_id, validate_lake


def test_lake_precisa_pertencer_ao_banco(tmp_path):
    dsn = "postgresql://user:password@host.example/db"
    with pytest.raises(ConfigurationError):
        validate_lake(tmp_path, dsn)
    marker = {"version": 1, "database_id": database_id(dsn)}
    (tmp_path / MARKER).write_text(json.dumps(marker), encoding="utf-8")
    validate_lake(tmp_path, dsn)
    with pytest.raises(ConfigurationError):
        validate_lake(tmp_path, "postgresql://user:password@host.example/outro")
    assert "password" not in json.dumps(marker)


def test_hidratacao_preserva_identificadores_uint64():
    valor = 17419780945612232033
    tabela = _arrow_rows(
        [(Decimal(valor), "ok")], pa.schema([("id", pa.uint64()), ("nome", pa.string())])
    )
    assert tabela.to_pylist() == [{"id": valor, "nome": "ok"}]


def test_url_de_erro_remove_chave_e_parametros():
    url = "https://user:password@firms.modaps.eosdis.nasa.gov/api/area/csv/chave-secreta/VIIRS?token=segredo"
    saida = safe_url(url)
    assert "chave-secreta" not in saida
    assert "segredo" not in saida
    assert "password" not in saida


def test_log_remove_senha_mesmo_quando_aparece_isolada(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:fake-password@host.example/db")
    assert run_process([sys.executable, "-c", "print('fake-password')"], tmp_path, 10)
    assert "fake-password" not in capsys.readouterr().out
