#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Market Data Manager - HRM Trading System.

Gestión centralizada de datos de mercado con validación estricta,
fallback entre fuentes y caché de datos validados.

Política de seguridad:
- No genera ni repara precios.
- Rechaza datos marcados como sintéticos.
- Rechaza OHLCV incompleto o incoherente.
- Rechaza velas abiertas u obsoletas.
- Valida cada fuente antes de aceptarla.
- No utiliza caché caducada como sustituto de datos actuales.
"""

import asyncio
import math
import time

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from core.logging import logger
from comms.config import config as global_config

from l1_operational.realtime_loader import RealTimeDataLoader
from l1_operational.data_feed import DataFeed
from l1_operational.market_data_validation import DURACIONES_MS


class FallbackStrategy(Enum):
    EXTERNAL_TO_REALTIME_TO_DATAFEED = "external->realtime->datafeed"
    REALTIME_TO_DATAFEED = "realtime->datafeed"
    DATAFEED_ONLY = "datafeed_only"


@dataclass
class CacheEntry:
    data: Dict[str, pd.DataFrame]
    timestamp: float
    source: str
    validation_passed: bool = True


class MarketDataValidationError(ValueError):
    """Datos de mercado que no superan las comprobaciones de seguridad."""


class MarketDataManager:
    REQUIRED_COLUMNS = (
        "open",
        "high",
        "low",
        "close",
        "volume",
    )

    TIMESTAMP_COLUMNS = (
        "timestamp",
        "open_time",
        "time",
        "datetime",
    )

    def __init__(
        self,
        config_dict: Optional[Any] = None,
        symbols: Optional[List[str]] = None,
        fallback_enabled: Optional[bool] = None,
        external_adapter: Optional[Any] = None,
        config: Optional[Any] = None,
    ):
        """
        Mantiene compatibilidad con las llamadas existentes de HRM.

        Se admiten:
            MarketDataManager()
            MarketDataManager(symbols=[...])
            MarketDataManager(symbols=[...], fallback_enabled=True)
            MarketDataManager(config_dict=..., symbols=[...])
            MarketDataManager(config=..., symbols=[...])
        """

        if config_dict is not None and config is not None:
            raise ValueError(
                "Utiliza config_dict o config, pero no ambos."
            )

        self.config = (
            config_dict
            if config_dict is not None
            else config
            if config is not None
            else global_config
        )

        configured_symbols = self._cfg(
            "SYMBOLS",
            ["BTCUSDT", "ETHUSDT"],
        )

        self.symbols = list(
            symbols if symbols is not None else configured_symbols
        )

        self.symbols = [
            str(symbol).strip().upper()
            for symbol in self.symbols
            if str(symbol).strip()
        ]

        if not self.symbols:
            raise ValueError(
                "MarketDataManager necesita al menos un símbolo."
            )

        self.validation_retries = max(
            1,
            int(self._cfg("VALIDATION_RETRIES", 3)),
        )

        self.cache_valid_seconds = max(
            0.0,
            float(self._cfg("CACHE_VALID_SECONDS", 30)),
        )

        if fallback_enabled is True:
            fallback_value = (
                FallbackStrategy.EXTERNAL_TO_REALTIME_TO_DATAFEED.value
            )
        elif fallback_enabled is False:
            fallback_value = FallbackStrategy.DATAFEED_ONLY.value
        else:
            fallback_value = self._cfg(
                "FALLBACK_STRATEGY",
                FallbackStrategy.EXTERNAL_TO_REALTIME_TO_DATAFEED.value,
            )

        self.fallback_strategy = self._parse_strategy(fallback_value)

        self.external_adapter = external_adapter
        self.realtime_loader = None
        self.data_feed = None

        self._cache: Optional[CacheEntry] = None
        self._cache_lock = asyncio.Lock()
        self._components_lock = asyncio.Lock()

        self._started = False
        self._closed = False

        self.paper_mode = self._to_bool(
            self._cfg("PAPER_MODE", True),
            default=True,
        )

        # Se conservan las claves históricas para no romper consumidores
        # de estadísticas que ya existen en HRM.
        self.stats = {
            "attempts": 0,
            "successes": 0,
            "fallbacks": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "validation_failures": 0,
            "repaired": 0,
            "source_failures": 0,
            "source_external": 0,
            "source_realtime": 0,
            "source_datafeed": 0,
            "last_source": None,
            "last_error": None,
        }

        if self.paper_mode:
            logger.info(
                "Paper mode: se permiten endpoints públicos MAINNET "
                "para obtener datos de mercado."
            )

        logger.info(
            "MarketDataManager inicializado con {} símbolos",
            len(self.symbols),
        )
        logger.info(
            "Estrategia: {} | Caché: {}s | Reintentos: {}",
            self.fallback_strategy.value,
            self.cache_valid_seconds,
            self.validation_retries,
        )

    # ================================================================
    # CONFIGURACIÓN
    # ================================================================

    def _cfg(self, key: str, default: Any = None) -> Any:
        try:
            if isinstance(self.config, dict):
                return self.config.get(key, default)

            getter = getattr(self.config, "get", None)

            if callable(getter):
                value = getter(key, default)
                return default if value is None else value

            return getattr(self.config, key, default)

        except Exception:
            return default

    @staticmethod
    def _to_bool(value: Any, default: bool = False) -> bool:
        if isinstance(value, bool):
            return value

        if value is None:
            return default

        if isinstance(value, (int, float)):
            return bool(value)

        if isinstance(value, str):
            normalized = value.strip().lower()

            if normalized in ("true", "1", "yes", "on"):
                return True

            if normalized in ("false", "0", "no", "off"):
                return False

        return default

    @staticmethod
    def _parse_strategy(value: Any) -> FallbackStrategy:
        if isinstance(value, FallbackStrategy):
            return value

        normalized = str(value).strip().lower()

        for strategy in FallbackStrategy:
            if normalized == strategy.value:
                return strategy

        aliases = {
            "external_realtime_datafeed":
                FallbackStrategy.EXTERNAL_TO_REALTIME_TO_DATAFEED,
            "realtime_datafeed":
                FallbackStrategy.REALTIME_TO_DATAFEED,
            "datafeed_only":
                FallbackStrategy.DATAFEED_ONLY,
        }

        if normalized in aliases:
            return aliases[normalized]

        logger.warning(
            "Estrategia de fallback desconocida ({}). "
            "Se utilizará external->realtime->datafeed.",
            value,
        )


        return FallbackStrategy.EXTERNAL_TO_REALTIME_TO_DATAFEED

    # ================================================================
    # INICIALIZACIÓN Y COMPATIBILIDAD
    # ================================================================

    async def _init_components(self) -> None:
        if self._closed:
            raise RuntimeError("MarketDataManager está cerrado.")

        async with self._components_lock:
            if self.realtime_loader is None:
                self.realtime_loader = RealTimeDataLoader(self.config)
                logger.info("RealTimeDataLoader inicializado.")

            if self.data_feed is None:
                self.data_feed = DataFeed(self.config)
                logger.info("DataFeed inicializado.")

    async def start(self) -> None:
        """
        Interfaz requerida por application/runner_module.py.

        Inicializa los componentes, pero no inicia un segundo ciclo de
        trading ni duplica los streams que gestiona el orquestador.
        """
        if self._closed:
            raise RuntimeError("No se puede iniciar un manager cerrado.")

        await self._init_components()
        self._started = True

        logger.info("MarketDataManager iniciado.")

    # ================================================================
    # TIMEFRAME Y TIMESTAMPS
    # ================================================================

    def _resolve_timeframe(
        self,
        frame: pd.DataFrame,
        timeframe: Optional[str] = None,
    ) -> str:
        value = timeframe

        if not value:
            value = frame.attrs.get("timeframe")

        if not value:
            value = self._cfg(
                "TIMEFRAME",
                self._cfg("DEFAULT_TIMEFRAME", "1m"),
            )

        value = str(value).strip()

        if value not in DURACIONES_MS:
            raise MarketDataValidationError(
                f"Timeframe no soportado: {value}"
            )

        return value

    @staticmethod
    def _normalize_timestamps(values: Any) -> pd.DatetimeIndex:
        parsed = pd.to_datetime(
            values,
            utc=True,
            errors="coerce",
        )

        index = pd.DatetimeIndex(parsed)

        if index.isna().any():
            raise MarketDataValidationError(
                "Hay timestamps nulos o no interpretables."
            )

        return index

    # ================================================================
    # VALIDACIÓN DE UN DATAFRAME
    # ================================================================

    def _validate_frame(
        self,
        symbol: str,
        frame: Any,
        timeframe: Optional[str] = None,
        source: Optional[str] = None,
    ) -> pd.DataFrame:

        if not isinstance(frame, pd.DataFrame):
            raise MarketDataValidationError(
                f"{symbol}: se esperaba un DataFrame, "
                f"se recibió {type(frame).__name__}."
            )

        if frame.empty:
            raise MarketDataValidationError(
                f"{symbol}: DataFrame vacío."
            )

        if frame.attrs.get("is_synthetic") is True:
            raise MarketDataValidationError(
                f"{symbol}: la fuente marca los datos como sintéticos."
            )

        result = frame.copy()
        result.columns = [
            str(column).strip().lower()
            for column in result.columns
        ]

        missing = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in result.columns
        ]

        if missing:
            raise MarketDataValidationError(
                f"{symbol}: faltan columnas OHLCV: {missing}."
            )

        timestamp_column = next(
            (
                column
                for column in self.TIMESTAMP_COLUMNS
                if column in result.columns
            ),
            None,
        )

        if timestamp_column is not None:
            timestamps = self._normalize_timestamps(
                result[timestamp_column]
            )
        elif isinstance(result.index, pd.DatetimeIndex):
            timestamps = self._normalize_timestamps(result.index)
        else:
            raise MarketDataValidationError(
                f"{symbol}: falta timestamp y el índice no es temporal."
            )

        if timestamps.has_duplicates:
            raise MarketDataValidationError(
                f"{symbol}: existen timestamps duplicados."
            )

        if not timestamps.is_monotonic_increasing:
            raise MarketDataValidationError(
                f"{symbol}: los timestamps están desordenados."
            )

        for column in self.REQUIRED_COLUMNS:
            result[column] = pd.to_numeric(
                result[column],
                errors="coerce",
            )

        numeric = result[list(self.REQUIRED_COLUMNS)]

        if numeric.isna().any().any():
            raise MarketDataValidationError(
                f"{symbol}: hay valores OHLCV nulos o no numéricos."
            )

        values = numeric.to_numpy(dtype=float)

        if not all(
            math.isfinite(float(value))
            for value in values.ravel()
        ):
            raise MarketDataValidationError(
                f"{symbol}: hay valores OHLCV no finitos."
            )

        prices = numeric[["open", "high", "low", "close"]]

        if (prices <= 0).any().any():
            raise MarketDataValidationError(
                f"{symbol}: hay precios iguales o inferiores a cero."
            )

        if (numeric["volume"] < 0).any():
            raise MarketDataValidationError(
                f"{symbol}: hay volumen negativo."
            )

        invalid_ohlc = (
            (numeric["high"] < numeric["low"])
            | (numeric["high"] < numeric["open"])
            | (numeric["high"] < numeric["close"])
            | (numeric["low"] > numeric["open"])
            | (numeric["low"] > numeric["close"])
        )

        if invalid_ohlc.any():
            raise MarketDataValidationError(
                f"{symbol}: incoherencia entre OHLC."
            )

        resolved_timeframe = self._resolve_timeframe(
            result,
            timeframe,
        )

        duration_ms = int(DURACIONES_MS[resolved_timeframe])

        now = pd.Timestamp.now(tz="UTC")
        last_open = timestamps[-1]
        last_close = last_open + pd.Timedelta(
            milliseconds=duration_ms
        )

        if last_close > now:
            raise MarketDataValidationError(
                f"{symbol}: la última vela está abierta."
            )

        age_seconds = (now - last_close).total_seconds()

        # DataFeed rechaza velas cuya antigüedad supera dos intervalos.
        # Se conserva ese mismo criterio en el gestor.
        max_age_seconds = max(
            30.0,
            (duration_ms / 1000.0) * 2.0,
            float(
                self._cfg("MAX_MARKET_DATA_AGE_SECONDS", 0) or 0
            ),
        )

        if age_seconds > max_age_seconds:
            raise MarketDataValidationError(
                f"{symbol}: última vela obsoleta "
                f"({age_seconds:.1f}s; máximo {max_age_seconds:.1f}s)."
            )

        # Mantener el índice temporal: otros módulos de HRM pueden
        # utilizarlo para indicadores y cálculos históricos.
        result.index = timestamps
        result.index.name = "timestamp"

        result.attrs.update(frame.attrs)
        result.attrs["symbol"] = symbol
        result.attrs["timeframe"] = resolved_timeframe
        result.attrs["validated"] = True
        result.attrs["is_closed"] = True
        result.attrs["last_candle_age_seconds"] = max(
            0.0,
            age_seconds,
        )

        if source:
            result.attrs["manager_source"] = source

        return result

    # ================================================================
    # VALIDACIÓN DE UN CONJUNTO DE SÍMBOLOS
    # ================================================================

    def _validate_data(
        self,
        data: Any,
        source: str = "unknown",
        required_symbols: Optional[Sequence[str]] = None,
        timeframe: Optional[str] = None,
    ) -> Dict[str, pd.DataFrame]:

        self.stats["attempts"] += 1

        if not isinstance(data, dict) or not data:
            raise MarketDataValidationError(
                f"{source}: no se recibió un diccionario de datos."
            )

        required = list(
            required_symbols
            if required_symbols is not None
            else self.symbols
        )

        missing = [
            symbol
            for symbol in required
            if symbol not in data
        ]

        if missing:
            raise MarketDataValidationError(
                f"{source}: faltan símbolos requeridos: {missing}."
            )

        validated = {}

        for symbol in required:
            validated[symbol] = self._validate_frame(
                symbol=symbol,
                frame=data[symbol],
                timeframe=timeframe,
                source=source,
            )

        self.stats["successes"] += 1
        return validated

    def _repair_symbol_data(
        self,
        symbol: str,
        data: Any,
    ) -> Optional[pd.DataFrame]:
        """
        Compatibilidad con código antiguo.

        No se reparan datos de mercado: una estructura incompleta o
        incorrecta debe rechazarse, nunca convertirse en precios válidos.
        """
        logger.warning(
            "{}: reparación automática deshabilitada por seguridad.",
            symbol,
        )
        return None
    # ================================================================
    # OBTENCIÓN DE DATOS: FUENTES Y FALLBACK
    # ================================================================

    async def _get_external_data(
        self,
        timeframe: str = "1m",
        limit: int = 1000,
    ) -> Dict[str, pd.DataFrame]:

        adapter = self.external_adapter

        if adapter is None:
            logger.debug("ExternalAdapter no configurado.")
            return {}

        try:
            component = None

            get_component = getattr(
                adapter,
                "get_component",
                None,
            )

            if callable(get_component):
                component = get_component("realtime_loader")

                if asyncio.iscoroutine(component):
                    component = await component

            if component is not None:
                method = getattr(
                    component,
                    "get_market_data",
                    None,
                )

                if callable(method):
                    result = method()

                    if asyncio.iscoroutine(result):
                        result = await result

                    return result or {}

            method = getattr(adapter, "get_market_data", None)

            if callable(method):
                result = method()

                if asyncio.iscoroutine(result):
                    result = await result

                return result or {}

            method = getattr(adapter, "fetch_market_data", None)

            if callable(method):
                result = method()

                if asyncio.iscoroutine(result):
                    result = await result

                return result or {}

            raise RuntimeError(
                "ExternalAdapter no ofrece una interfaz de descarga compatible."
            )

        except asyncio.CancelledError:
            raise

        except Exception as exc:
            logger.warning(
                "ExternalAdapter falló: {}",
                exc,
            )
            raise

    async def _get_realtime_data(
        self,
        timeframe: str = "1m",
        limit: int = 1000,
    ) -> Dict[str, pd.DataFrame]:

        await self._init_components()

        logger.info(
            "Solicitando snapshots a RealTimeDataLoader."
        )

        result = await self.realtime_loader.get_realtime_data()

        return result or {}

    async def _get_datafeed_data(
        self,
        timeframe: str = "1m",
        limit: int = 1000,
    ) -> Dict[str, pd.DataFrame]:

        await self._init_components()

        logger.info(
            "Solicitando datos históricos a DataFeed: "
            "timeframe={}, limit={}",
            timeframe,
            limit,
        )

        result = await self.data_feed.get_market_data(
            timeframe=timeframe,
            limit=limit,
            raise_on_error=True,
        )

        return result or {}

    def _source_sequence(self):
        if (
            self.fallback_strategy
            == FallbackStrategy.DATAFEED_ONLY
        ):
            return [
                ("datafeed", self._get_datafeed_data),
            ]

        if (
            self.fallback_strategy
            == FallbackStrategy.REALTIME_TO_DATAFEED
        ):
            return [
                ("realtime", self._get_realtime_data),
                ("datafeed", self._get_datafeed_data),
            ]

        return [
            ("external", self._get_external_data),
            ("realtime", self._get_realtime_data),
            ("datafeed", self._get_datafeed_data),
        ]

    # ================================================================
    # CACHÉ
    # ================================================================

    async def _update_cache(
        self,
        data: Dict[str, pd.DataFrame],
        source: str,
        merge: bool = False,
    ) -> None:
        """
        Actualiza la caché.

        Por defecto sustituye el conjunto anterior. No se fusionan
        descargas de fuentes distintas durante una obtención normal.
        """

        if not data:
            return

        snapshot = {
            symbol: frame.copy()
            for symbol, frame in data.items()
        }

        async with self._cache_lock:
            if merge and self._cache is not None:
                current_age = time.time() - self._cache.timestamp

                if 0 <= current_age <= self.cache_valid_seconds:
                    merged = {
                        symbol: frame.copy()
                        for symbol, frame in self._cache.data.items()
                    }
                    merged.update(snapshot)
                    snapshot = merged

            self._cache = CacheEntry(
                data=snapshot,
                timestamp=time.time(),
                source=source,
                validation_passed=True,
            )

        logger.debug(
            "Caché actualizada desde {}: {} símbolos.",
            source,
            len(snapshot),
        )

    async def _get_cached_data(
        self,
        required_symbols: Optional[Sequence[str]] = None,
        timeframe: Optional[str] = None,
    ) -> Optional[Dict[str, pd.DataFrame]]:

        async with self._cache_lock:
            entry = self._cache

            if entry is None:
                self.stats["cache_misses"] += 1
                return None

            age = time.time() - entry.timestamp

            if age < 0 or age > self.cache_valid_seconds:
                self._cache = None
                self.stats["cache_misses"] += 1
                return None

            required = list(
                required_symbols
                if required_symbols is not None
                else self.symbols
            )

            if any(
                symbol not in entry.data
                for symbol in required
            ):
                self.stats["cache_misses"] += 1
                return None

            snapshot = {
                symbol: entry.data[symbol].copy()
                for symbol in required
            }

            try:
                validated = self._validate_data(
                    snapshot,
                    source=entry.source,
                    required_symbols=required,
                    timeframe=timeframe,
                )

            except Exception as exc:
                logger.warning(
                    "Caché descartada por validación: {}",
                    exc,
                )
                self._cache = None
                self.stats["cache_misses"] += 1
                return None

            self.stats["cache_hits"] += 1

            logger.debug(
                "Cache hit: {} (edad {:.2f}s).",
                entry.source,
                age,
            )

            return validated

    async def clear_cache(self) -> None:
        async with self._cache_lock:
            self._cache = None

    # ================================================================
    # MÉTODO PRINCIPAL
    # ================================================================

    async def get_market_data(
        self,
        timeframe: str = "1m",
        limit: int = 1000,
        force_refresh: bool = False,
        required_symbols: Optional[Sequence[str]] = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Obtiene datos de mercado validados.

        La fuente se acepta únicamente después de validar todos los
        símbolos solicitados. Si falla, se intenta la siguiente fuente.

        Devuelve {} si ninguna fuente proporciona datos válidos.
        Nunca devuelve una caché caducada.
        """

        if self._closed:
            raise RuntimeError("MarketDataManager está cerrado.")

        required = list(
            required_symbols
            if required_symbols is not None
            else self.symbols
        )

        if not required:
            raise ValueError(
                "No hay símbolos requeridos."
            )

        self.stats["attempts"] += 1

        if not force_refresh:
            cached = await self._get_cached_data(
                required_symbols=required,
                timeframe=timeframe,
            )

            if cached is not None:
                return cached

        errors = []
        sources = self._source_sequence()

        for source_index, (source_name, source_method) in enumerate(sources):

            if source_index > 0:
                self.stats["fallbacks"] += 1

            for attempt in range(self.validation_retries):
                try:
                    raw_data = await source_method(
                        timeframe=timeframe,
                        limit=limit,
                    )

                    if not raw_data:
                        raise MarketDataValidationError(
                            f"{source_name}: fuente sin datos."
                        )

                    validated = self._validate_data(
                        raw_data,
                        source=source_name,
                        required_symbols=required,
                        timeframe=timeframe,
                    )

                    await self._update_cache(
                        validated,
                        source=source_name,
                        merge=False,
                    )

                    stat_key = f"source_{source_name}"

                    if stat_key in self.stats:
                        self.stats[stat_key] += 1

                    self.stats["last_source"] = source_name
                    self.stats["last_error"] = None

                    logger.info(
                        "Datos aceptados desde {} para {}.",
                        source_name,
                        required,
                    )

                    return validated

                except asyncio.CancelledError:
                    raise

                except Exception as exc:
                    self.stats["validation_failures"] += 1
                    self.stats["source_failures"] += 1

                    error = (
                        f"{source_name}, intento "
                        f"{attempt + 1}/{self.validation_retries}: {exc}"
                    )

                    errors.append(error)
                    self.stats["last_error"] = str(exc)

                    logger.warning(
                        "Fuente rechazada: {}",
                        error,
                    )

                    if attempt + 1 < self.validation_retries:
                        await asyncio.sleep(
                            min(0.25 * (attempt + 1), 1.0)
                        )

        logger.error(
            "Todas las fuentes de datos han fallado: {}",
            " | ".join(errors),
        )

        # No se recupera una caché caducada ni se inventan precios.
        return {}

    # ================================================================
    # INTERFACES DE COMPATIBILIDAD CON HRM
    # ================================================================

    async def get_data_with_fallback(
        self,
        timeframe: str = "1m",
        limit: int = 1000,
    ) -> Dict[str, pd.DataFrame]:
        """
        Nombre utilizado por app/datos_mercado.py.
        """
        return await self.get_market_data(
            timeframe=timeframe,
            limit=limit,
        )

    async def get_market_data_with_fallback(
        self,
        timeframe: str = "1m",
        limit: int = 1000,
    ) -> Dict[str, pd.DataFrame]:
        """
        Alias de compatibilidad.
        """
        return await self.get_market_data(
            timeframe=timeframe,
            limit=limit,
        )

    async def refresh_data(
        self,
        timeframe: str = "1m",
        limit: int = 1000,
    ) -> Dict[str, pd.DataFrame]:

        await self.clear_cache()

        return await self.get_market_data(
            timeframe=timeframe,
            limit=limit,
            force_refresh=True,
        )

    # ================================================================
    # WARMUP
    # ================================================================

    async def force_warmup(
        self,
        symbol: str = "BTCUSDT",
        timeframe: str = "1m",
        limit: int = 400,
    ) -> bool:
        """
        Descarga y valida el histórico de un símbolo.

        Conserva la firma utilizada por app/datos_mercado.py y
        orquestacion/gestor_mercado.py.
        """

        if self._closed:
            raise RuntimeError("MarketDataManager está cerrado.")

        await self._init_components()

        symbol = str(symbol).strip().upper()

        if not symbol:
            raise ValueError("Símbolo vacío en warmup.")

        try:
            frame = await self.data_feed.fetch_ohlcv(
                symbol=symbol,
                timeframe=timeframe,
                limit=limit,
            )

            validated = self._validate_data(
                {symbol: frame},
                source="datafeed",
                required_symbols=[symbol],
                timeframe=timeframe,
            )

            # El warmup individual no mezcla ni modifica los datos
            # de otros símbolos que ya estén en caché.
            await self._update_cache(
                validated,
                source="datafeed",
                merge=True,
            )

            logger.info(
                "Warmup validado correctamente para {} "
                "({} velas, {}).",
                symbol,
                len(validated[symbol]),
                timeframe,
            )

            return True

        except asyncio.CancelledError:
            raise

        except Exception as exc:
            logger.error(
                "Warmup rechazado para {}: {}",
                symbol,
                exc,
            )
            return False

    async def warmup_all_symbols(
        self,
        timeframe: str = "1m",
        limit: int = 100,
    ) -> bool:
        """
        Calienta todos los símbolos configurados.

        Devuelve True solo cuando todos los símbolos han superado
        la descarga y validación.
        """

        if self._closed:
            raise RuntimeError("MarketDataManager está cerrado.")

        results = await asyncio.gather(
            *(
                self.force_warmup(
                    symbol=symbol,
                    timeframe=timeframe,
                    limit=limit,
                )
                for symbol in self.symbols
            ),
            return_exceptions=True,
        )

        status = {}

        for symbol, result in zip(self.symbols, results):
            if isinstance(result, BaseException):
                if isinstance(result, asyncio.CancelledError):
                    raise result

                logger.error(
                    "Warmup fallido para {}: {}",
                    symbol,
                    result,
                )
                status[symbol] = False
            else:
                status[symbol] = bool(result)

        successful = sum(
            1 for value in status.values() if value
        )

        logger.info(
            "Warmup finalizado: {}/{} símbolos validados.",
            successful,
            len(self.symbols),
        )

        return all(status.values())

    def is_warmed_up(
        self,
        symbol: Optional[str] = None,
    ) -> bool:
        """
        Comprueba que existen datos de warmup en caché y que siguen
        dentro del TTL configurado.
        """

        entry = self._cache

        if entry is None:
            return False

        age = time.time() - entry.timestamp

        if age < 0 or age > self.cache_valid_seconds:
            return False

        if symbol is not None:
            return (
                symbol in entry.data
                and isinstance(entry.data[symbol], pd.DataFrame)
                and not entry.data[symbol].empty
            )

        return all(
            item in entry.data
            for item in self.symbols
        )

    # ================================================================
    # ACTUALIZACIÓN INDIVIDUAL
    # ================================================================

    async def update_symbol_in_cache(
        self,
        symbol: str,
        df: pd.DataFrame,
    ) -> bool:
        """
        Actualiza un símbolo sin aceptar datos que no superen
        la validación OHLCV.
        """

        if self._closed:
            raise RuntimeError("MarketDataManager está cerrado.")

        symbol = str(symbol).strip().upper()

        try:
            validated = self._validate_data(
                {symbol: df},
                source="individual_update",
                required_symbols=[symbol],
            )

            await self._update_cache(
                validated,
                source="individual_update",
                merge=True,
            )

            return True

        except asyncio.CancelledError:
            raise

        except Exception as exc:
            logger.error(
                "Actualización rechazada para {}: {}",
                symbol,
                exc,
            )
            return False

    # ================================================================
    # PRECIOS Y ESTADÍSTICAS
    # ================================================================

    async def get_market_prices(self) -> Dict[str, float]:
        """
        Devuelve los últimos cierres de los DataFrames validados.
        """

        data = await self.get_market_data()

        prices = {}

        for symbol, frame in data.items():
            try:
                price = float(frame["close"].iloc[-1])

                if math.isfinite(price) and price > 0:
                    prices[symbol] = price

            except (
                KeyError,
                TypeError,
                ValueError,
                IndexError,
            ):
                logger.exception(
                    "No se pudo obtener el cierre de {}.",
                    symbol,
                )

        return prices

    def get_stats(self) -> Dict[str, Any]:
        result = dict(self.stats)

        entry = self._cache

        result.update({
            "cache_available": entry is not None,
            "cache_age_seconds": (
                round(time.time() - entry.timestamp, 3)
                if entry is not None
                else None
            ),
            "cache_source": (
                entry.source
                if entry is not None
                else None
            ),
            "configured_symbols": list(self.symbols),
            "fallback_strategy": self.fallback_strategy.value,
            "paper_mode": self.paper_mode,
            "started": self._started,
            "closed": self._closed,
        })

        return result

    # ================================================================
    # CIERRE
    # ================================================================

    async def close(self) -> None:
        if self._closed:
            return

        self._closed = True

        components = (
            ("realtime_loader", self.realtime_loader),
            ("data_feed", self.data_feed),
        )

        for component_name, component in components:
            if component is None:
                continue

            close_method = getattr(component, "close", None)

            if not callable(close_method):
                continue

            try:
                result = close_method()

                if asyncio.iscoroutine(result):
                    await result

            except asyncio.CancelledError:
                raise

            except Exception as exc:
                logger.exception(
                    "Error cerrando {}: {}",
                    component_name,
                    exc,
                )

        async with self._cache_lock:
            self._cache = None

        self._started = False

        logger.info("MarketDataManager cerrado.")


# ================================================================
# FUNCIÓN DE COMPATIBILIDAD
# ================================================================

async def get_market_data_with_fallback() -> Dict[str, pd.DataFrame]:
    """
    Función utilizada por código antiguo que importa directamente
    get_market_data_with_fallback desde system.market_data_manager.
    """

    manager = MarketDataManager()

    try:
        return await manager.get_market_data(
            force_refresh=True,
        )

    finally:
        await manager.close()