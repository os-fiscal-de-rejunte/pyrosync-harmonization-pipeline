import json
import unicodedata
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

from shapely import Point, STRtree
from shapely.geometry import shape

ARQUIVO = Path(__file__).parent / "recursos" / "natural_earth_50m_paises.geojson"
ARQUIVO_PAISES_DETALHADOS = Path(__file__).parent / "recursos" / "natural_earth_10m_paises.zip"
ARQUIVO_REGIOES = Path(__file__).parent / "recursos" / "natural_earth_10m_regioes.zip"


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
            for campo in (
                "ADMIN",
                "NAME",
                "NAME_LONG",
                "NAME_EN",
                "NAME_PT",
                "NAME_ES",
                "NAME_FR",
                "ISO_A2",
                "ISO_A3",
                "ADM0_A3",
            ):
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


@lru_cache(maxsize=2)
def carregar_pais_detalhado(arquivo, identificador):
    with ZipFile(arquivo) as pacote:
        return shape(json.loads(pacote.read(f"{identificador}.json")))


class PaisesDetalhados:
    def __init__(self, arquivo=ARQUIVO_PAISES_DETALHADOS):
        self.arquivo = arquivo
        with ZipFile(arquivo) as pacote:
            registros = json.loads(pacote.read("index.json"))
        self.indice = {}
        for registro in registros:
            for nome in registro["nomes"]:
                self.indice.setdefault(normalizar(nome), registro)

    def obter(self, nome):
        registro = self.indice.get(normalizar(nome))
        if registro is None:
            raise ValueError("País não encontrado.")
        geometria = carregar_pais_detalhado(self.arquivo, registro["id"])
        return registro["nome"], geometria


@lru_cache(maxsize=1)
def paises_detalhados():
    return PaisesDetalhados()


class Regioes:
    def __init__(self, arquivo=ARQUIVO_REGIOES):
        self.arquivo = arquivo
        with ZipFile(arquivo) as pacote:
            registros = json.loads(pacote.read("index.json"))
        self.indice = {}
        for registro in registros:
            for nome in registro["nomes"]:
                self.indice.setdefault(normalizar(nome), []).append(registro)

    def obter(self, nome, pais=None):
        encontrados = self.indice.get(normalizar(nome), [])
        if pais:
            encontrados = [r for r in encontrados if normalizar(r["pais"]) == normalizar(pais)]
        encontrados = list({r["id"]: r for r in encontrados}.values())
        if not encontrados:
            raise ValueError(
                "Região não encontrada. Informe um estado, província ou uma área por coordenadas."
            )
        if len(encontrados) > 1:
            paises_encontrados = sorted({r["pais"] for r in encontrados})
            raise ValueError("Região ambígua. Informe o país: " + ", ".join(paises_encontrados))
        registro = encontrados[0]
        with ZipFile(self.arquivo) as pacote:
            geometria = shape(json.loads(pacote.read(f"{registro['id']}.json")))
        return registro["nome"], registro["pais"], geometria


@lru_cache(maxsize=1)
def regioes_administrativas():
    return Regioes()
