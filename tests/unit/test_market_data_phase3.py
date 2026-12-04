"""Pruebas de aceptación de la integración pública de datos Binance (Fase 3)."""

from datetime import datetime, timezone
import pandas as pd
import pytest

from l1_operational.market_data_validation import validar_ohlcv
from l1_operational.data_feed import DataFeed
from l1_operational.binance_client import BinanceClient
from l1_operational.realtime_loader import RealTimeDataLoader


def vela(timestamp=None, close="100"):
    if timestamp is None:
        timestamp = int(datetime.now(timezone.utc).timestamp() * 1000) // 60_000 * 60_000 - 60_000
    return [timestamp, "99", "101", "98", close, "12"]


def test_respuesta_valida_identifica_origen_y_recepcion():
    df = validar_ohlcv([vela()], "BTCUSDT", "1m")
    assert len(df) == 1
    assert df.attrs["source"] == "BINANCE"
    assert df.attrs["data_type"] == "HISTORICAL"
    assert df.attrs["is_closed"] is True
    assert df.attrs["received_at"]


def test_respuesta_vacia_no_fabrica_datos():
    assert validar_ohlcv([], "BTCUSDT", "1m").empty


@pytest.mark.parametrize("filas", [
    [vela(), vela()],
    [vela(), vela(int(datetime.now(timezone.utc).timestamp() * 1000) - 180_000)],
    [[-1, "1", "2", "1", "1", "1"]],
    [[vela()[0], "NaN", "2", "1", "1", "1"]],
    [[vela()[0], "1", "2", "0", "1", "-1"]],
])
def test_rechaza_duplicados_huecos_timestamps_y_valores_invalidos(filas):
    with pytest.raises(ValueError):
        validar_ohlcv(filas, "BTCUSDT", "1m")


def test_rechaza_temporalidad_no_soportada():
    with pytest.raises(ValueError):
        validar_ohlcv([vela()], "BTCUSDT", "7m")


@pytest.mark.asyncio
async def test_datafeed_usa_cliente_binance_y_marca_historico():
    class ClienteFalso:
        async def get_klines(self, symbol, timeframe, limit):
            assert symbol == "BTCUSDT"
            assert timeframe == "1m"
            return [vela()]
    feed = DataFeed({"SYMBOLS": ["BTCUSDT"]}, cliente=ClienteFalso())
    df = await feed.fetch_ohlcv("BTC/USDT", "1m", 10)
    assert df.attrs["source"] == "BINANCE"
    assert df.attrs["data_type"] == "HISTORICAL"


def test_paper_no_exige_credenciales_privadas():
    cliente = BinanceClient({"PAPER_MODE": True, "BINANCE_API_KEY": "", "BINANCE_API_SECRET": ""})
    assert cliente.paper_mode is True
    assert cliente.exchange is None
    assert cliente.public_exchange is None
    import asyncio
    asyncio.run(cliente.close())


def test_cambio_de_simbolo_y_temporalidad_queda_validado():
    evento = {"k": {"s": "ETHUSDT", "i": "5m", "x": True}}
    cargador = RealTimeDataLoader({"SYMBOLS": ["BTCUSDT"]})
    with pytest.raises(ValueError):
        import asyncio
        asyncio.run(cargador._procesar_evento("BTCUSDT", "1m", evento))
    import asyncio
    asyncio.run(cargador.close())


@pytest.mark.asyncio
async def test_respuesta_vacia_del_cliente_no_crea_velas():
    class ClienteFalso:
        async def get_klines(self, *args):
            return []
    feed = DataFeed({}, cliente=ClienteFalso())
    assert (await feed.fetch_ohlcv("BTCUSDT")).empty


def test_vela_abierta_no_se_entrega_a_modelos():
    ahora = int(datetime.now(timezone.utc).timestamp() * 1000)
    inicio_vela_actual = ahora // 60_000 * 60_000
    assert validar_ohlcv([vela(inicio_vela_actual)], "BTCUSDT", "1m").empty


@pytest.mark.asyncio
async def test_datos_historicos_obsoletos_se_rechazan():
    timestamp_antiguo = 1_600_000_000_000
    class ClienteFalso:
        async def get_klines(self, *args):
            return [vela(timestamp_antiguo)]
    feed = DataFeed({}, cliente=ClienteFalso())
    with pytest.raises(ValueError, match="obsoleto"):
        await feed.fetch_ohlcv("BTCUSDT", "1m", 10)


def test_stream_sin_recepcion_no_se_considera_actualizado():
    cargador = RealTimeDataLoader({"SYMBOLS": ["BTCUSDT"]})
    assert cargador.datos_actualizados("BTCUSDT") is False
    import asyncio
    asyncio.run(cargador.close())


@pytest.mark.asyncio
async def test_websocket_reintenta_tras_desconexion(monkeypatch):
    import l1_operational.realtime_loader as modulo
    cargador = RealTimeDataLoader({"SYMBOLS": ["BTCUSDT"]})
    intentos = {"cantidad": 0}

    class Conexion:
        async def __aenter__(self):
            intentos["cantidad"] += 1
            if intentos["cantidad"] == 2:
                cargador._closed = True
            return self
        async def __aexit__(self, *args):
            return False
        def __aiter__(self):
            return self
        async def __anext__(self):
            raise StopAsyncIteration

    def conectar(*args, **kwargs):
        if intentos["cantidad"] == 0:
            intentos["cantidad"] += 1
            raise OSError("desconexión simulada de transporte")
        return Conexion()

    async def esperar(_):
        return None

    monkeypatch.setattr(modulo.websockets, "connect", conectar)
    monkeypatch.setattr(modulo.asyncio, "sleep", esperar)
    await cargador._mantener_stream("BTCUSDT", "1m")
    assert intentos["cantidad"] == 2
    assert cargador.estado_conexion["BTCUSDT"] == "DISCONNECTED"
    await cargador.close()


@pytest.mark.asyncio
async def test_error_de_conexion_no_se_convierte_en_datos():
    class ClienteFalso:
        async def get_klines(self, *args):
            raise OSError("sin conexión")
    feed = DataFeed({}, cliente=ClienteFalso())
    with pytest.raises(OSError):
        await feed.fetch_ohlcv("BTCUSDT", "1m", 10)


@pytest.mark.asyncio
async def test_evento_websocket_cerrado_se_publica_en_message_bus():
    from comms.message_bus import MessageBus
    bus = MessageBus()
    recibido = []
    async def handler(mensaje):
        recibido.append(mensaje.payload)
    await bus.subscribe("market.data", handler)
    cargador = RealTimeDataLoader({"SYMBOLS": ["BTCUSDT"]}, message_bus=bus)
    timestamp = int(datetime.now(timezone.utc).timestamp() * 1000) // 60_000 * 60_000 - 60_000
    evento = {"k": {
        "s": "BTCUSDT", "i": "1m", "x": True, "t": timestamp, "T": timestamp + 59_999,
        "o": "99", "h": "101", "l": "98", "c": "100", "v": "12"
    }}
    await cargador._procesar_evento("BTCUSDT", "1m", evento)
    await bus.esperar_pendientes()
    assert len(recibido) == 1
    assert recibido[0]["source"] == "BINANCE"
    assert recibido[0]["data_type"] == "REALTIME"
    assert recibido[0]["is_closed"] is True
    await cargador.close()
