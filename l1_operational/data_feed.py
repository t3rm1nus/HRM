
"""Feed único de datos históricos públicos de Binance."""

import asyncio
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import pandas as pd

from core.logging import logger
from .binance_client import BinanceClient
from .market_data_validation import DURACIONES_MS, validar_ohlcv


COLUMNAS_OHLCV = [
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
]


class DataFeed:
    """
    Obtiene OHLCV real mediante el cliente público compartido de Binance.

    Garantías:
    - No genera precios ni velas sintéticas.
    - Conserva la procedencia de los datos.
    - Descarta velas todavía abiertas.
    - Rechaza datos históricos obsoletos.
    - Permite detectar errores de descarga por símbolo.
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        cliente: Optional[BinanceClient] = None,
    ):
        self.config = self._normalizar_configuracion(config)

        self.symbols = [
            str(s).replace("/", "").strip().upper()
            for s in self.config.get(
                "SYMBOLS",
                ["BTCUSDT", "ETHUSDT"],
            )
        ]

        if not self.symbols:
            raise ValueError("DataFeed necesita al menos un símbolo")

        self.binance_client = cliente or BinanceClient({
            **self.config,
            "PAPER_MODE": True,
        })

        self._propietario_cliente = cliente is None
        self._closed = False

        self.ultimos_errores: Dict[str, str] = {}

    @staticmethod
    def _normalizar_configuracion(config: Any) -> dict:
        if config is None:
            return {}

        if isinstance(config, dict):
            return dict(config)

        if hasattr(config, "model_dump"):
            resultado = config.model_dump()
            if isinstance(resultado, dict):
                return resultado

        if hasattr(config, "dict"):
            resultado = config.dict()
            if isinstance(resultado, dict):
                return resultado

        if hasattr(config, "__dataclass_fields__"):
            from dataclasses import asdict
            return asdict(config)

        raise TypeError(
            "Configuración de DataFeed no compatible: "
            f"{type(config).__name__}"
        )

    # ------------------------------------------------------------------
    # DATOS HISTÓRICOS
    # ------------------------------------------------------------------

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1m",
        limit: int = 1000,
    ) -> pd.DataFrame:
        """
        Descarga velas reales de Binance.

        Devuelve únicamente velas cerradas para evitar que los indicadores
        históricos utilicen una vela cuyo OHLCV todavía está cambiando.
        """

        if self._closed:
            raise RuntimeError("DataFeed está cerrado")

        simbolo = str(symbol).replace("/", "").strip().upper()

        if not simbolo:
            raise ValueError("El símbolo no puede estar vacío")

        if timeframe not in DURACIONES_MS:
            raise ValueError(
                f"Timeframe no soportado por DataFeed: {timeframe}"
            )

        velas = await self.binance_client.get_klines(
            simbolo,
            timeframe,
            limit,
        )

        if not velas:
            logger.warning(
                "Binance no devolvió velas para {} ({})",
                simbolo,
                timeframe,
            )

            df_vacio = pd.DataFrame(
                columns=["open", "high", "low", "close", "volume"],
                index=pd.DatetimeIndex(
                    [],
                    tz="UTC",
                    name="timestamp",
                ),
            )

            df_vacio.attrs.update({
                "source": "BINANCE",
                "data_type": "HISTORICAL",
                "symbol": simbolo,
                "timeframe": timeframe,
                "is_closed": True,
                "is_synthetic": False,
                "received_at": datetime.now(timezone.utc).isoformat(),
            })

            return df_vacio

        # Binance devuelve 12 campos por kline:
        # open_time, open, high, low, close, volume,
        # close_time, quote_volume, trades, taker_buy_base,
        # taker_buy_quote, ignore.
        #
        # HRM utiliza los seis primeros.
        filas = []

        for indice, vela in enumerate(velas):
            if not isinstance(vela, (list, tuple)) or len(vela) < 6:
                raise ValueError(
                    f"Vela Binance inválida para {simbolo}, "
                    f"posición {indice}"
                )

            filas.append(list(vela[:6]))

        df = pd.DataFrame(
            filas,
            columns=COLUMNAS_OHLCV,
        )

        df = validar_ohlcv(
            df,
            simbolo,
            timeframe,
            origen="HISTORICAL",
        )

        if df.empty:
            logger.warning(
                "No hay velas válidas disponibles para {} ({})",
                simbolo,
                timeframe,
            )

            df_vacio = pd.DataFrame(
                columns=["open", "high", "low", "close", "volume"],
                index=pd.DatetimeIndex(
                    [],
                    tz="UTC",
                    name="timestamp",
                ),
            )

            df_vacio.attrs.update({
                "source": "BINANCE",
                "data_type": "HISTORICAL",
                "symbol": simbolo,
                "timeframe": timeframe,
                "is_closed": True,
                "is_synthetic": False,
                "received_at": datetime.now(timezone.utc).isoformat(),
            })

            return df_vacio

        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError(
                "validar_ohlcv debe devolver un DataFrame "
                "con DatetimeIndex"
            )

        if df.index.tz is None:
            raise ValueError(
                "Las marcas temporales OHLCV deben incluir zona horaria"
            )

        df = df.sort_index()

        # Evita duplicados temporales.
        if df.index.has_duplicates:
            raise ValueError(
                f"Binance devolvió timestamps duplicados para {simbolo}"
            )

        duracion_ms = DURACIONES_MS[timeframe]
        ahora = pd.Timestamp.now(tz="UTC")

        # El timestamp de Binance representa el inicio de la vela.
        # Una vela solo se considera cerrada cuando ha transcurrido
        # toda su duración.
        fin_velas = df.index + pd.to_timedelta(
            duracion_ms,
            unit="ms",
        )

        df = df.loc[fin_velas <= ahora].copy()

        if df.empty:
            raise RuntimeError(
                f"No hay velas cerradas disponibles para {simbolo}"
            )

        ultima = df.index[-1]
        fin_ultima = ultima + pd.to_timedelta(
            duracion_ms,
            unit="ms",
        )

        antiguedad_ms = (
            ahora - fin_ultima
        ).total_seconds() * 1000

        if antiguedad_ms > duracion_ms * 2:
            raise ValueError(
                f"OHLCV obsoleto para {simbolo}: "
                f"última vela cerrada {ultima.isoformat()}, "
                f"antigüedad {antiguedad_ms:.0f} ms"
            )

        recibido = datetime.now(timezone.utc)

        df.attrs.update({
            "source": "BINANCE",
            "data_type": "HISTORICAL",
            "symbol": simbolo,
            "timeframe": timeframe,
            "received_at": recibido.isoformat(),
            "last_candle_open": ultima.isoformat(),
            "last_candle_close": fin_ultima.isoformat(),
            "is_closed": True,
            "is_synthetic": False,
            "latency_ms": max(
                0,
                int((recibido.timestamp() * 1000) - fin_ultima.timestamp() * 1000),
            ),
        })

        self.ultimos_errores.pop(simbolo, None)

        return df

    # ------------------------------------------------------------------
    # DESCARGA MULTISÍMBOLO
    # ------------------------------------------------------------------

    async def get_market_data(
        self,
        timeframe: str = "1m",
        limit: int = 1000,
        raise_on_error: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        """
        Descarga datos para todos los símbolos configurados.

        Por defecto falla de forma explícita si algún símbolo no puede
        descargarse. Así no se entrega un conjunto parcial que pueda
        confundirse con un conjunto completo de mercado.
        """

        if self._closed:
            raise RuntimeError("DataFeed está cerrado")

        resultados = await asyncio.gather(
            *(
                self.fetch_ohlcv(
                    simbolo,
                    timeframe=timeframe,
                    limit=limit,
                )
                for simbolo in self.symbols
            ),
            return_exceptions=True,
        )

        datos: Dict[str, pd.DataFrame] = {}
        errores: Dict[str, str] = {}

        for simbolo, resultado in zip(self.symbols, resultados):
            if isinstance(resultado, BaseException):
                if isinstance(resultado, asyncio.CancelledError):
                    raise resultado

                errores[simbolo] = str(resultado)

                logger.error(
                    "Error descargando datos reales de {}: {}",
                    simbolo,
                    resultado,
                )
            elif isinstance(resultado, pd.DataFrame) and not resultado.empty:
                datos[simbolo] = resultado
            else:
                errores[simbolo] = (
                    "Binance no proporcionó un DataFrame OHLCV válido"
                )

        self.ultimos_errores = errores

        if errores and raise_on_error:
            detalle = "; ".join(
                f"{simbolo}: {error}"
                for simbolo, error in errores.items()
            )

            raise RuntimeError(
                "No se pudo completar la descarga de datos de mercado. "
                f"No se entregarán datos parciales: {detalle}"
            )

        return datos

    # ------------------------------------------------------------------
    # CIERRE
    # ------------------------------------------------------------------

    async def close(self):
        if self._closed:
            return

        self._closed = True

        if self._propietario_cliente:
            await self.binance_client.close()

        logger.info("DataFeed cerrado")
