import pytest

import backend.preview as preview


def test_preview_nao_executa_modelo_sem_credenciais(monkeypatch):
    estados = []
    monkeypatch.setattr(preview, "update_status", lambda **values: estados.append(values))
    monkeypatch.setattr(preview, "update_model", lambda: pytest.fail("modelo sem credenciais"))

    def parar(_segundos):
        raise RuntimeError("fim do teste")

    monkeypatch.setattr(preview.time, "sleep", parar)
    with pytest.raises(RuntimeError, match="fim do teste"):
        preview.worker()
    assert "desativado" in estados[0]["harmonizador"]
    assert estados[-1]["modelo"] == "credenciais NASA ausentes"
