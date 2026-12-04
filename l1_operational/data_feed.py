"""Feed único de datos históricos públicos de Binance."""

import asyncio
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import pandas as pd

from core.logging import logger
from .binance_client import BinanceClient
from .market_data_validation import DURACIONES_MS, validar_ohlcv


class DataFeed:
    """Obtiene OHLCV real mediante el cliente público compartido de Binance."""

    def __init__(self, config: Optional[Dict[str, Any]] = None, cliente: Optional[BinanceClient] = None):
        self.config = config or {}
        self.symbols = [str(s).replace("/", "").upper() for s in self.config.get("SYMBOLS", ["BTCUSDT", "ETHUSDT"])]
        self.binance_client = cliente or BinanceClient({**self.config, "PAPER_MODE": True})
        self._propietario_cliente = cliente is None
        self._closed = False

    async def fetch_ohlcv(self, symbol: str, timeframe: str = "1m", limit: int = 1000) -> pd.DataFrame:
        if self._closed:
            raise RuntimeError("DataFeed está cerrado")
        simbolo = str(symbol).replace("/", "").upper()
        velas = await self.binance_client.get_klines(simbolo, timeframe, limit)
        if not velas:
            logger.warning("Binance no devolvió OHLCV para {}", simbolo)
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df = pd.DataFrame(velas, columns=[
            "timestamp", "open", "high", "low", "close", "volume"
        ])
        df = validar_ohlcv(df, simbolo, timeframe, origen="HISTORICAL")
        if df.empty:
            return df
        ultima = df.index[-1]
        ahora = pd.Timestamp.now(tz="UTC")
        duracion_ms = DURACIONES_MS[timeframe]
        if (ahora - ultima).total_seconds() * 1000 > duracion_ms * 2:
            raise ValueError(f"OHLCV obsoleto para {simbolo}: última vela {ultima.isoformat()}")
        df.attrs.update({
            "source": "BINANCE",
            "data_type": "HISTORICAL",
            "symbol": simbolo,
            "timeframe": timeframe,
            "received_at": datetime.now(timezone.utc).isoformat(),
        })
        return df

    async def get_market_data(self) -> Dict[str, pd.DataFrame]:
        resultados = await asyncio.gather(
            *(self.fetch_ohlcv(simbolo) for simbolo in self.symbols),
            return_exceptions=True,
        )
        datos = {}
        for simbolo, resultado in zip(self.symbols, resultados):
            if isinstance(resultado, Exception):
                logger.error("Error descargando {}: {}", simbolo, resultado)
            elif not resultado.empty:
                datos[simbolo] = resultado
        return datos

    async def close(self):
        if not self._closed:
            self._closed = True
            if self._propietario_cliente:
                await self.binance_client.close()
