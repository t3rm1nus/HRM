"""Pruebas de la política de seguridad PAPER/LIVE de la orquestación."""
import pytest

from orquestacion import seguridad_modo
from orquestacion.constantes import MODO_REAL, MODO_SIMULADO


class EsperaLiveEspia:
    """Doble de prueba: registra si se inició la cuenta atrás de LIVE."""

    def __init__(self) -> None:
        self.llamadas = 0

    async def __call__(self) -> None:
        self.llamadas += 1


@pytest.fixture
def espera_live(monkeypatch):
    espia = EsperaLiveEspia()
    monkeypatch.setattr(seguridad_modo, "esperar_confirmacion_live", espia)
    return espia


def fijar_entorno(monkeypatch, binance: str, paper: str, habilitado: str) -> None:
    monkeypatch.setenv("BINANCE_MODE", binance)
    monkeypatch.setenv("PAPER_MODE", paper)
    monkeypatch.setenv("HRM_ENABLE_LIVE_TRADING", habilitado)


@pytest.mark.asyncio
async def test_paper_no_se_toca(monkeypatch, espera_live):
    fijar_entorno(monkeypatch, "paper", "true", "false")
    await seguridad_modo.aplicar_politica_modo_live()
    assert espera_live.llamadas == 0


@pytest.mark.asyncio
async def test_live_sin_paper_false_explicito_fuerza_paper(monkeypatch, espera_live):
    fijar_entorno(monkeypatch, "live", "true", "true")
    await seguridad_modo.aplicar_politica_modo_live()
    assert seguridad_modo.leer_variable("PAPER_MODE", "") == "true"
    assert seguridad_modo.leer_variable("BINANCE_MODE", "") == "paper"
    assert espera_live.llamadas == 0


@pytest.mark.asyncio
async def test_live_sin_habilitar_trading_fuerza_paper(monkeypatch, espera_live):
    fijar_entorno(monkeypatch, "live", "false", "false")
    await seguridad_modo.aplicar_politica_modo_live()
    assert seguridad_modo.leer_variable("BINANCE_MODE", "") == "paper"
    assert seguridad_modo.leer_variable("PAPER_MODE", "") == "true"
    assert espera_live.llamadas == 0


@pytest.mark.asyncio
async def test_live_habilitado_explicitamente_inicia_cuenta_atras(monkeypatch, espera_live):
    fijar_entorno(monkeypatch, "live", "false", "true")
    await seguridad_modo.aplicar_politica_modo_live()
    assert espera_live.llamadas == 1
    assert seguridad_modo.leer_variable("BINANCE_MODE", "") == "live"


def test_modo_operacion_es_simulado_salvo_paper_false(monkeypatch):
    monkeypatch.setenv("PAPER_MODE", "true")
    assert seguridad_modo.determinar_modo_operacion() == MODO_SIMULADO
    monkeypatch.delenv("PAPER_MODE")
    assert seguridad_modo.determinar_modo_operacion() == MODO_SIMULADO
    monkeypatch.setenv("PAPER_MODE", "FALSE")
    assert seguridad_modo.determinar_modo_operacion() == MODO_REAL
