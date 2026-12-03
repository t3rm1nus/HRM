"""Regresión: el tiempo real debe pedir tantas velas como el warmup (L3 necesita 360)."""
import pandas as pd
import pytest

from l1_operational.realtime_loader import RealTimeDataLoader

VELAS_MINIMAS_L3 = 360


@pytest.mark.asyncio
async def test_pide_velas_suficientes_para_la_ventana_de_l3(monkeypatch):
    limites_pedidos = []
    velas_falsas = pd.DataFrame({"close": [1.0]})

    # MOCK: se sustituye la llamada HTTP a Binance; solo se comprueba el límite solicitado.
    async def descarga_falsa(self, symbol, timeframe="1m", limit=0):
        limites_pedidos.append(limit)
        return velas_falsas

    monkeypatch.setattr(RealTimeDataLoader, "fetch_realtime_data", descarga_falsa)
    cargador = RealTimeDataLoader({"SYMBOLS": ["BTCUSDT", "ETHUSDT"]})

    await cargador.get_realtime_data()

    assert limites_pedidos == [RealTimeDataLoader.VELAS_TIEMPO_REAL] * 2
    assert RealTimeDataLoader.VELAS_TIEMPO_REAL >= VELAS_MINIMAS_L3
