import io
from datetime import UTC, datetime

import pytest
from fastapi import HTTPException
from PIL import Image
from shapely.geometry import Polygon

from backend.historico_mensal import limites_bloco, mascarar, periodo


def test_mes_inclui_dias_do_mes_e_rejeita_datas_invalidas():
    assert tuple(map(str, periodo("2024-02"))) == ("2024-02-01", "2024-02-29")
    with pytest.raises(HTTPException):
        periodo("2024-13")
    with pytest.raises(HTTPException):
        periodo(f"{datetime.now(UTC).year + 1}-01")


def test_blocos_seguem_a_grade_geografica_do_cesium():
    assert limites_bloco(0, 0, 0) == (-180, -90, 0, 90)
    assert limites_bloco(0, 1, 0) == (0, -90, 180, 90)
    with pytest.raises(HTTPException):
        limites_bloco(0, 2, 0)


def test_recorte_mantem_somente_o_pais_e_respeita_buracos():
    imagem = Image.new("RGBA", (256, 256), (235, 48, 46, 255))
    original = io.BytesIO()
    imagem.save(original, format="PNG")
    pais = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)],
                   holes=[[(4, 4), (6, 4), (6, 6), (4, 6)]])
    resultado = Image.open(io.BytesIO(mascarar(original.getvalue(), pais, (-5, -5, 15, 15))))
    assert resultado.getpixel((64, 64))[3] == 255
    assert resultado.getpixel((128, 128))[3] == 0
    assert resultado.getpixel((10, 10))[3] == 0
