import json
import unicodedata
from functools import lru_cache
from pathlib import Path

from shapely import Point, STRtree
from shapely.geometry import shape

ARQUIVO = Path(__file__).parent / "recursos" / "natural_earth_50m_paises.geojson"


def normalizar(texto):
    decomposicao = unicodedata.normalize("NFKD", texto.strip())
    return "".join(c for c in decomposicao if not unicodedata.combining(c)).casefold()


class Paises:
    def __init__(self, arquivo=ARQUIVO):
        dados = json.loads(arquivo.read_text(encoding="utf-8"))
        self.geometrias = []
        self.nomes = []
        self.indice = {}
        for feicao in dados["features"]:
            propriedades = feicao.get("properties") or {}
            nome = propriedades.get("ADMIN")
            if not nome or not feicao.get("geometry"):
                continue
            geometria = shape(feicao["geometry"])
            posicao = len(self.geometrias)
            self.geometrias.append(geometria)
            self.nomes.append(nome)
            for campo in ("ADMIN", "NAME", "NAME_EN", "ISO_A2", "ISO_A3", "ADM0_A3"):
                valor = propriedades.get(campo)
                if isinstance(valor, str) and valor and valor != "-99":
                    self.indice.setdefault(normalizar(valor), posicao)
        if not self.geometrias:
            raise ValueError("Limites geográficos não encontrados.")
        self.arvore = STRtree(self.geometrias)
        self.indice["brasil"] = self.indice["brazil"]
        self.indice["estados unidos"] = self.indice["united states of america"]

    def obter(self, nome):
        posicao = self.indice.get(normalizar(nome))
        if posicao is None:
            raise ValueError("País não encontrado.")
        return self.nomes[posicao], self.geometrias[posicao]

    def pais(self, latitude, longitude):
        ponto = Point(longitude, latitude)
        for indice in self.arvore.query(ponto):
            posicao = int(indice)
            if self.geometrias[posicao].covers(ponto):
                return self.nomes[posicao]
        return None


@lru_cache(maxsize=1)
def paises():
    return Paises()
