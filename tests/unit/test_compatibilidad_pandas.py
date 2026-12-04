"""Regresión: pandas 3 eliminó ``fillna(method=...)`` y el clasificador de régimen
degradaba en silencio porque capturaba la excepción.

Los datos OHLCV son SINTÉTICOS (paseo aleatorio con semilla fija): solo sirven para
ejercitar el cálculo real de features, no representan mercado.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from l3_strategy.regime_features import calculate_regime_features

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
CARPETAS_EXCLUIDAS = {"archived", "tests", "node_modules", "frontend", ".git"}
SEMILLA_SINTETICA = 20260101
VELAS_SINTETICAS = 120
POSICION_VELA_CON_HUECO = 30
COLUMNAS_BOLLINGER = ("bollinger_upper", "bollinger_middle", "bollinger_lower")


def _crear_velas_sinteticas_con_hueco() -> pd.DataFrame:
    generador = np.random.default_rng(SEMILLA_SINTETICA)
    cierre = 100 + np.cumsum(generador.normal(0, 1, VELAS_SINTETICAS))
    velas = pd.DataFrame(
        {
            "open": cierre,
            "high": cierre + 1,
            "low": cierre - 1,
            "close": cierre,
            "volume": generador.uniform(10, 20, VELAS_SINTETICAS),
        }
    )
    velas.loc[POSICION_VELA_CON_HUECO, "close"] = np.nan
    return velas


def _listar_archivos_de_produccion() -> list[Path]:
    carpetas_excluidas = CARPETAS_EXCLUIDAS | {
        ".venv",
        "venv",
        "env",
        ".tox",
        ".mypy_cache",
        ".pytest_cache",
        "__pycache__",
        "site-packages",
        "build",
        "dist",
    }

    archivos = []

    for ruta in RAIZ_PROYECTO.rglob("*.py"):
        relativa = ruta.relative_to(RAIZ_PROYECTO)

        if any(
            parte in carpetas_excluidas
            for parte in relativa.parts
        ):
            continue

        archivos.append(ruta)

    return archivos


def _contiene_fillna_con_method(ruta: Path) -> bool:
    arbol = ast.parse(
        ruta.read_text(
            encoding="utf-8-sig",
            errors="replace",
        )
    )
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Call) and getattr(nodo.func, "attr", "") == "fillna":
            if any(argumento.arg == "method" for argumento in nodo.keywords):
                return True
    return False


def test_features_de_regimen_incluyen_bollinger_con_huecos_en_los_datos():
    features = calculate_regime_features(_crear_velas_sinteticas_con_hueco())

    for columna in COLUMNAS_BOLLINGER:
        assert columna in features.columns, f"Falta {columna}: el cálculo degradó"


def test_features_de_regimen_no_dejan_valores_nulos():
    features = calculate_regime_features(_crear_velas_sinteticas_con_hueco())

    assert not features.isna().any().any()


@pytest.mark.parametrize("ruta", _listar_archivos_de_produccion(), ids=lambda r: str(r.relative_to(RAIZ_PROYECTO)))
def test_el_codigo_no_usa_fillna_con_argumento_method(ruta: Path):
    assert not _contiene_fillna_con_method(ruta), (
        "fillna(method=...) no existe en pandas 3; usar .ffill() o .bfill()"
    )
