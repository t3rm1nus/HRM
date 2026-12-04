"""Carga OHLCV y mantiene streams públicos de Binance con reconexión."""

import asyncio
import json
from datetime import datetime, timezone
from typing import Dict, Optional

import pandas as pd
import websockets

from core.logging import logger
from comms.message_bus import Message, MessageBus
from .binance_client import BinanceClient
from .data_feed import DataFeed


class RealTimeDataLoader:
    """Orquesta snapshots históricos y eventos WebSocket de mercado."""

    VELAS_TIEMPO_REAL = 400
    URL_WEBSOCKET = "wss://stream.binance.com:9443/ws"

    def __init__(self, config_dict=None, cliente=None, message_bus: Optional[MessageBus] = None):
        self.config = config_dict or {}
        self.symbols = [str(s).replace("/", "").upper() for s in self.config.get("SYMBOLS", ["BTCUSDT", "ETHUSDT"])]
        self.binance_client = cliente or BinanceClient({**self.config, "PAPER_MODE": True})
        self._propietario_cliente = cliente is None
        self.data_feed = DataFeed(self.config, cliente=self.binance_client)
        self.message_bus = message_bus
        self._closed = False
        self._stream_tasks = []
        self.estado_conexion = {simbolo: "DISCONNECTED" for simbolo in self.symbols}
        self.ultima_recepcion = {}

    async def fetch_realtime_data(self, symbol: str, timeframe: str = "1m", limit: int = 200) -> pd.DataFrame:
        """Obtiene snapshot REST real; el origen queda marcado como histórico."""
        return await self.data_feed.fetch_ohlcv(symbol, timeframe, limit)

    async def get_realtime_data(self) -> Dict[str, pd.DataFrame]:
        resultados = await asyncio.gather(
            *(self.fetch_realtime_data(s, limit=self.VELAS_TIEMPO_REAL) for s in self.symbols),
            return_exceptions=True,
        )
        return {
            simbolo: resultado
            for simbolo, resultado in zip(self.symbols, resultados)
            if isinstance(resultado, pd.DataFrame) and not resultado.empty
        }

    async def start_realtime(self, timeframe: str = "1m"):
        """Inicia un stream por símbolo; no declara conectado hasta recibir datos."""
        if self._closed:
            raise RuntimeError("RealTimeDataLoader está cerrado")
        if self._stream_tasks:
            return
        for simbolo in self.symbols:
            tarea = asyncio.create_task(self._mantener_stream(simbolo, timeframe))
            self._stream_tasks.append(tarea)

    async def _mantener_stream(self, simbolo: str, timeframe: str):
        """Reconecta con espera exponencial y marca explícitamente la desconexión."""
        intento = 0
        while not self._closed:
            url = f"{self.URL_WEBSOCKET}/{simbolo.lower()}@kline_{timeframe}"
            try:
                async with websockets.connect(url, ping_interval=20, ping_timeout=20, close_timeout=5) as ws:
                    intento = 0
                    self.estado_conexion[simbolo] = "CONNECTED"
                    async for mensaje in ws:
                        if self._closed:
                            break
                        await self._procesar_evento(simbolo, timeframe, json.loads(mensaje))
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self.estado_conexion[simbolo] = "DISCONNECTED"
                logger.warning("WebSocket {} desconectado: {}", simbolo, error)
                intento += 1
                await asyncio.sleep(min(30, 2 ** min(intento, 5)))
        self.estado_conexion[simbolo] = "DISCONNECTED"

    async def _procesar_evento(self, simbolo: str, timeframe: str, evento: dict):
        """Valida un kline WebSocket y publica únicamente velas cerradas."""
        kline = evento.get("k")
        if not isinstance(kline, dict) or kline.get("s") != simbolo or kline.get("i") != timeframe:
            raise ValueError("Evento WebSocket de Binance incompatible con símbolo/temporalidad")
        recibido = datetime.now(timezone.utc)
        self.ultima_recepcion[simbolo] = recibido
        self.estado_conexion[simbolo] = "CONNECTED"
        if not kline.get("x", False):
            return
        fila = [[kline.get("t"), kline.get("o"), kline.get("h"), kline.get("l"), kline.get("c"), kline.get("v")]]
        from .market_data_validation import validar_ohlcv
        df = validar_ohlcv(fila, simbolo, timeframe, origen="REALTIME")
        if df.empty:
            return
        df.attrs["received_at"] = recibido.isoformat()
        df.attrs["latency_ms"] = max(0, int(recibido.timestamp() * 1000) - int(kline.get("T", 0)))
        if self.message_bus is not None:
            await self.message_bus.publish(Message(
                topic="market.data",
                payload={
                    "symbol": simbolo, "timeframe": timeframe,
                    "timestamp": df.index[-1].isoformat(),
                    "received_at": recibido.isoformat(),
                    "source": "BINANCE", "data_type": "REALTIME",
                    "is_closed": True, "latency_ms": df.attrs["latency_ms"],
                    "ohlcv": df.iloc[-1].to_dict(),
                },
            ))

    def datos_actualizados(self, simbolo: str, max_age_seconds: int = 90) -> bool:
        """Indica si el stream está conectado y la última recepción no está obsoleta."""
        recibido = self.ultima_recepcion.get(simbolo)
        if self.estado_conexion.get(simbolo) != "CONNECTED" or recibido is None:
            return False
        return (datetime.now(timezone.utc) - recibido).total_seconds() <= max_age_seconds

    async def close(self):
        if self._closed:
            return
        self._closed = True
        for tarea in self._stream_tasks:
            tarea.cancel()
        if self._stream_tasks:
            await asyncio.gather(*self._stream_tasks, return_exceptions=True)
        if self._propietario_cliente:
            await self.binance_client.close()
        logger.info("RealTimeDataLoader cerrado")
