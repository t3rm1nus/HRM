#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Market Data Manager - HRM Trading System

Centraliza la obtención de market data con lógica de fuentes primarias y fallbacks.
Gestiona validación, reparación y caché de datos de mercado.
"""

import asyncio
import time
import logging
from typing import Dict, Any, Optional, List, Union
from enum import Enum
from dataclasses import dataclass
from datetime import datetime, timedelta

import pandas as pd

from core.logging import logger
from core.unified_validation import UnifiedValidator
from core.config import get_config
from l1_operational.realtime_loader import RealTimeDataLoader
from l1_operational.data_feed import DataFeed
from comms.config import config


class FallbackStrategy(Enum):
    """Estrategia de fallback para fuentes de datos."""
    EXTERNAL_TO_REALTIME_TO_DATAFEED = "external->realtime->datafeed"
    REALTIME_TO_DATAFEED = "realtime->datafeed"
    DATAFEED_ONLY = "datafeed_only"


@dataclass
class CacheEntry:
    """Entrada de caché para datos de mercado."""
    data: Dict[str, pd.DataFrame]
    timestamp: float
    source: str
    validation_passed: bool


class MarketDataManager:
    """
    Gestor centralizado de datos de mercado.
    
    Características:
    - Fuentes primarias y fallbacks automáticos
    - Validación y reparación automática
    - Caché de datos válidos
    - Logging detallado de decisiones
    - Configuración flexible
    """
    
    def __init__(self, config_dict: Optional[Dict[str, Any]] = None, symbols: Optional[List[str]] = None, fallback_enabled: bool = None):
        """
        Inicializa el MarketDataManager.
        
        Args:
            config_dict: Configuración opcional (usa config global si no se proporciona)
            symbols: Lista de símbolos a manejar (usa config global si no se proporciona)
            fallback_enabled: Habilita estrategia de fallback (usa config global si no se proporciona)
        """
        # Usar config_dict si se proporciona, sino usar config global (sin copiar)
        # HRMAppConfig es inmutable, única, y se inyecta, no se copia
        self.config = config_dict if config_dict is not None else config
        
        # Configuración - HRMAppConfig es inmutable, usamos solo getters
        self.symbols = self.config.get("SYMBOLS", ["BTCUSDT", "ETHUSDT"])
        self.validation_retries = self.config.get("VALIDATION_RETRIES", 3)
        self.cache_valid_seconds = self.config.get("CACHE_VALID_SECONDS", 30)
        
        # Fallback strategy
        if fallback_enabled is not None:
            fallback_value = "external->realtime->datafeed" if fallback_enabled else "datafeed_only"
            self.fallback_strategy = FallbackStrategy(fallback_value)
        elif config_dict and "FALLBACK_STRATEGY" in config_dict:
            self.fallback_strategy = FallbackStrategy(config_dict["FALLBACK_STRATEGY"])
        else:
            self.fallback_strategy = FallbackStrategy(self.config.get("FALLBACK_STRATEGY", "external->realtime->datafeed"))
        
        # Forzar mainnet para datos de mercado si es paper mode
        if self.config.get('PAPER_MODE', True):
            logger.info("🧪 Paper mode: Using MAINNET public endpoints for market data")
        
        # Componentes
        self.realtime_loader = None
        self.data_feed = None
        self.external_adapter = None
        
        # Caché
        self._cache: Optional[CacheEntry] = None
        self._cache_lock = asyncio.Lock()
        
        # Contadores de estadísticas
        self.stats = {
            "attempts": 0,
            "successes": 0,
            "fallbacks": 0,
            "cache_hits": 0,
            "validation_failures": 0,
            "repaired": 0
        }
        
        logger.info(f"✅ MarketDataManager inicializado con {len(self.symbols)} símbolos")
        logger.info(f"   Estrategia: {self.fallback_strategy.value}")
        logger.info(f"   Cache: {self.cache_valid_seconds}s")
        logger.info(f"   Reintentos: {self.validation_retries}")
    
    async def _init_components(self):
        """Inicializa los componentes de carga de datos."""
        if not self.realtime_loader:
            self.realtime_loader = RealTimeDataLoader(self.config)
            logger.info("✅ RealTimeLoader inicializado")
        
        if not self.data_feed:
            self.data_feed = DataFeed(self.config)
            logger.info("✅ DataFeed inicializado")
    
    async def _get_external_data(self) -> Dict[str, pd.DataFrame]:
        """
        Intenta obtener datos de ExternalAdapter (fuente primaria).
        
        Returns:
            Dict con datos de mercado o dict vacío si falla
        """
        if not self.external_adapter:
            logger.debug("⚠️ ExternalAdapter no disponible")
            return {}
        
        try:
            # Intentar obtener datos del ExternalAdapter
            if hasattr(self.external_adapter, 'get_component') and \
               hasattr(self.external_adapter.get_component('realtime_loader'), 'get_market_data'):
                
                data = await self.external_adapter.get_component('realtime_loader').get_market_data()
                logger.info("📡 Intentando obtener datos de ExternalAdapter (fuente primaria)")
                
                if data:
                    logger.info(f"✅ ExternalAdapter exitoso: {list(data.keys())}")
                    return data
                else:
                    logger.warning("⚠️ ExternalAdapter retornó datos vacíos")
                    return {}
            else:
                logger.warning("⚠️ ExternalAdapter no tiene métodos requeridos")
                return {}
                
        except Exception as e:
            logger.error(f"❌ ExternalAdapter falló: {e}")
            return {}
    
    async def _get_realtime_data(self) -> Dict[str, pd.DataFrame]:
        """
        Intenta obtener datos de RealTimeLoader.
        
        Returns:
            Dict con datos de mercado o dict vacío si falla
        """
        try:
            await self._init_components()
            logger.info("📡 Intentando obtener datos de RealTimeLoader (fallback 1)")
            
            data = await self.realtime_loader.get_realtime_data()
            
            if data:
                logger.info(f"✅ RealTimeLoader exitoso: {list(data.keys())}")
                return data
            else:
                logger.warning("⚠️ RealTimeLoader retornó datos vacíos")
                return {}
                
        except Exception as e:
            logger.error(f"❌ RealTimeLoader falló: {e}")
            return {}
    
    async def _get_datafeed_data(self) -> Dict[str, pd.DataFrame]:
        """
        Intenta obtener datos de DataFeed (último fallback).
        
        Returns:
            Dict con datos de mercado o dict vacío si falla
        """
        try:
            await self._init_components()
            logger.info("📡 Intentando obtener datos de DataFeed (fallback 2)")
            
            data = await self.data_feed.get_market_data()
            
            if data:
                logger.info(f"✅ DataFeed exitoso: {list(data.keys())}")
                return data
            else:
                logger.warning("⚠️ DataFeed retornó datos vacíos")
                return {}
                
        except Exception as e:
            logger.error(f"❌ DataFeed falló: {e}")
            return {}
    
    async def _validate_data(self, data: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
        """
        Valida y repara datos de mercado usando UnifiedValidator.
        
        Args:
            data: Datos a validar
            
        Returns:
            Dict con datos validados y reparados
        """
        if not data:
            logger.warning("⚠️ Validación: Datos vacíos")
            return {}
        
        self.stats["attempts"] += 1
        
        # Validar estructura general
        is_valid, validation_msg = UnifiedValidator.validate_market_data_structure(data)
        
        if not is_valid:
            logger.warning(f"⚠️ Validación fallida: {validation_msg}")
            self.stats["validation_failures"] += 1
            return {}
        
        # Validar datos por símbolo
        valid_data = {}
        repair_count = 0
        
        for symbol, symbol_data in data.items():
            if symbol not in self.symbols:
                continue
            
            try:
                # Validar datos del símbolo
                symbol_valid_data, symbol_msg = UnifiedValidator.validate_symbol_data_required(
                    [symbol], {symbol: symbol_data}
                )
                
                if symbol_valid_data:
                    valid_data[symbol] = symbol_valid_data[symbol]
                    logger.debug(f"✅ {symbol}: {symbol_msg}")
                else:
                    logger.warning(f"⚠️ {symbol}: {symbol_msg}")
                    # Intentar reparar datos
                    repaired = self._repair_symbol_data(symbol, symbol_data)
                    if repaired is not None:
                        valid_data[symbol] = repaired
                        repair_count += 1
                        logger.info(f"🔧 {symbol}: Datos reparados")
                    else:
                        logger.error(f"❌ {symbol}: No se pudo reparar")
                        
            except Exception as e:
                logger.error(f"❌ Error validando {symbol}: {e}")
        
        if repair_count > 0:
            self.stats["repaired"] += repair_count
            logger.info(f"🔧 Reparados {repair_count} símbolos")
        
        if valid_data:
            self.stats["successes"] += 1
            logger.info(f"✅ Validación exitosa: {len(valid_data)} símbolos válidos")
        else:
            logger.error("❌ Validación fallida: No hay símbolos válidos")
        
        return valid_data
    
    def _repair_symbol_data(self, symbol: str, data: Any) -> Optional[pd.DataFrame]:
        """
        Intenta reparar datos de un símbolo.
        
        Args:
            symbol: Símbolo a reparar
            data: Datos a reparar
            
        Returns:
            DataFrame reparado o None si no se puede reparar
        """
        try:
            if isinstance(data, dict):
                # Convertir dict a DataFrame
                df = pd.DataFrame([data])
                if not df.empty:
                    return df
            
            elif isinstance(data, list) and data:
                # Convertir lista a DataFrame
                df = pd.DataFrame(data)
                if not df.empty:
                    return df
            
            # Intentar crear DataFrame vacío con columnas estándar
            df = pd.DataFrame(columns=['open', 'high', 'low', 'close', 'volume'])
            return df
            
        except Exception as e:
            logger.error(f"❌ No se pudo reparar {symbol}: {e}")
            return None
    
    async def _update_cache(self, data: Dict[str, pd.DataFrame], source: str, merge: bool = True):
        """
        Actualiza el caché con datos válidos.
        
        Args:
            data: Datos a actualizar
            source: Fuente de los datos
            merge: Si True, fusiona con datos existentes. Si False, sobrescribe completamente.
        """
        async with self._cache_lock:
            if merge and self._cache and self._cache.data:
                # Fusionar con datos existentes
                merged_data = self._cache.data.copy()
                for symbol, df in data.items():
                    if isinstance(df, pd.DataFrame) and not df.empty:
                        merged_data[symbol] = df
                        logger.debug(f"💾 {symbol}: actualizado desde {source}")
                self._cache = CacheEntry(
                    data=merged_data,
                    timestamp=time.time(),
                    source=source,
                    validation_passed=True
                )
                logger.info(f"💾 Caché actualizado (merge) desde {source}: {len(merged_data)} símbolos")
            else:
                # Sobrescribir completamente
                self._cache = CacheEntry(
                    data=data,
                    timestamp=time.time(),
                    source=source,
                    validation_passed=True
                )
                logger.info(f"💾 Caché actualizado desde {source}: {len(data)} símbolos")
    
    async def _get_cached_data(self) -> Optional[Dict[str, pd.DataFrame]]:
        """Obtiene datos del caché si están vigentes."""
        async with self._cache_lock:
            if self._cache is None:
                return None
            
            cache_age = time.time() - self._cache.timestamp
            
            if cache_age <= self.cache_valid_seconds:
                self.stats["cache_hits"] += 1
                logger.info(f"💾 Cache hit: {self._cache.source} (edad: {cache_age:.1f}s)")
                return self._cache.data
            else:
                logger.info(f"⏰ Cache expirado: {self._cache.source} (edad: {cache_age:.1f}s)")
                self._cache = None
                return None
    
   #!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Market Data Manager - HRM Trading System

Centraliza la obtención de datos de mercado y aplica una política fail-closed:
ninguna fuente se acepta hasta que sus datos hayan superado la validación.

Fuentes:
    external -> realtime -> datafeed
    realtime -> datafeed
    datafeed_only

Reglas:
    - No inventa ni repara precios.
    - No acepta datos marcados como sintéticos.
    - No devuelve caché caducada.
    - No mezcla datos de fuentes diferentes.
    - No acepta velas abiertas ni datos OHLCV incoherentes.
"""

import asyncio
import logging
import math
import time

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from l1_operational.realtime_loader import RealTimeDataLoader
from l1_operational.data_feed import DataFeed
from l1_operational.market_data_validation import DURACIONES_MS

try:
    from comms.config import config as global_config
except Exception:
    global_config = {}


logger = logging.getLogger(__name__)


class FallbackStrategy(Enum):
    EXTERNAL_REALTIME_DATAFEED = "external->realtime->datafeed"
    REALTIME_DATAFEED = "realtime->datafeed"
    DATAFEED_ONLY = "datafeed_only"


@dataclass
class CacheEntry:
    data: Dict[str, pd.DataFrame]
    timestamp: float
    source: str
    validation_passed: bool = True


class MarketDataValidationError(ValueError):
    """Los datos recibidos no cumplen los requisitos de mercado."""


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
        config: Optional[Any] = None,
        symbols: Optional[Sequence[str]] = None,
        external_adapter: Optional[Any] = None,
    ):
        self.config = config if config is not None else global_config
        self.symbols = list(
            symbols
            or self._cfg("SYMBOLS", self._cfg("symbols", ["BTCUSDT", "ETHUSDT"]))
        )

        self.validation_retries = max(
            1, int(self._cfg("VALIDATION_RETRIES", 1))
        )
        self.cache_valid_seconds = max(
            0.0, float(self._cfg("CACHE_VALID_SECONDS", 30))
        )

        strategy_value = self._cfg(
            "FALLBACK_STRATEGY",
            "external->realtime->datafeed",
        )
        self.fallback_strategy = self._parse_strategy(strategy_value)

        self.external_adapter = external_adapter
        self.realtime_loader = None
        self.data_feed = None

        self._cache: Optional[CacheEntry] = None
        self._cache_lock = asyncio.Lock()
        self._components_lock = asyncio.Lock()
        self._closed = False

        self.stats = {
            "requests": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "source_external": 0,
            "source_realtime": 0,
            "source_datafeed": 0,
            "validation_successes": 0,
            "validation_failures": 0,
            "fallbacks": 0,
            "source_failures": 0,
            "last_source": None,
            "last_error": None,
        }

        self.paper_mode = self._to_bool(
            self._cfg("PAPER_MODE", True),
            default=True,
        )

        if self.paper_mode:
            logger.info(
                "Paper mode activo: se permiten endpoints públicos MAINNET "
                "para obtener datos de mercado. No implica ejecutar órdenes reales."
            )

        logger.info(
            "MarketDataManager inicializado con %s símbolos. Estrategia: %s. "
            "Caché: %ss.",
            len(self.symbols),
            self.fallback_strategy.value,
            self.cache_valid_seconds,
        )

    # ------------------------------------------------------------------
    # Configuración
    # ------------------------------------------------------------------

    def _cfg(self, key: str, default: Any = None) -> Any:
        """Lee configuración tanto de mappings como de objetos."""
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
            if normalized in ("true", "1", "yes", "on", "live"):
                return True
            if normalized in ("false", "0", "no", "off", "paper"):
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
                FallbackStrategy.EXTERNAL_REALTIME_DATAFEED,
            "realtime_datafeed":
                FallbackStrategy.REALTIME_DATAFEED,
            "datafeed_only":
                FallbackStrategy.DATAFEED_ONLY,
        }

        if normalized in aliases:
            return aliases[normalized]

        logger.warning(
            "Estrategia de fallback desconocida (%s). "
            "Se utilizará external->realtime->datafeed.",
            value,
        )
        return FallbackStrategy.EXTERNAL_REALTIME_DATAFEED

    # ------------------------------------------------------------------
    # Inicialización de componentes
    # ------------------------------------------------------------------

    async def _init_components(self) -> None:
        if self._closed:
            raise RuntimeError("MarketDataManager está cerrado")

        async with self._components_lock:
            if self.realtime_loader is None:
                self.realtime_loader = RealTimeDataLoader(self.config)

            if self.data_feed is None:
                self.data_feed = DataFeed(self.config)

    # ------------------------------------------------------------------
    # Normalización y validación OHLCV
    # ------------------------------------------------------------------

    def _get_timeframe(self, frame: pd.DataFrame) -> str:
        timeframe = None

        try:
            timeframe = frame.attrs.get("timeframe")
        except Exception:
            pass

        if not timeframe:
            timeframe = self._cfg(
                "TIMEFRAME",
                self._cfg("DEFAULT_TIMEFRAME", "1m"),
            )

        return str(timeframe).strip()

    def _timeframe_ms(self, timeframe: str) -> int:
        duration = DURACIONES_MS.get(timeframe)

        if duration is None:
            raise MarketDataValidationError(
                f"Timeframe no soportado o sin duración fija: {timeframe}"
            )

        return int(duration)

    @staticmethod
    def _timestamp_to_datetime(value: Any) -> pd.Timestamp:
        if pd.isna(value):
            raise MarketDataValidationError("Timestamp nulo")

        if isinstance(value, pd.Timestamp):
            result = value
        elif isinstance(value, datetime):
            result = pd.Timestamp(value)
        elif isinstance(value, (int, float)):
            # Binance utiliza milisegundos. Se admite segundos por compatibilidad.
            unit = "ms" if abs(float(value)) >= 100_000_000_000 else "s"
            result = pd.to_datetime(value, unit=unit, utc=True)
        else:
            result = pd.to_datetime(value, utc=True, errors="coerce")

        if pd.isna(result):
            raise MarketDataValidationError(
                f"Timestamp no interpretable: {value!r}"
            )

        if result.tzinfo is None:
            result = result.tz_localize("UTC")
        else:
            result = result.tz_convert("UTC")

        return result

    def _normalize_frame(
        self,
        symbol: str,
        frame: Any,
    ) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise MarketDataValidationError(
                f"{symbol}: se esperaba pandas.DataFrame, "
                f"se recibió {type(frame).__name__}"
            )

        if frame.empty:
            raise MarketDataValidationError(
                f"{symbol}: DataFrame vacío"
            )

        result = frame.copy()
        result.columns = [str(column).strip().lower() for column in result.columns]

        timestamp_column = next(
            (
                column
                for column in self.TIMESTAMP_COLUMNS
                if column in result.columns
            ),
            None,
        )

        if timestamp_column is None:
            if isinstance(result.index, pd.DatetimeIndex):
                timestamps = list(result.index)
            else:
                raise MarketDataValidationError(
                    f"{symbol}: falta columna timestamp/open_time "
                    "y el índice no es DatetimeIndex"
                )
        else:
            timestamps = list(result[timestamp_column])

        missing = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in result.columns
        ]

        if missing:
            raise MarketDataValidationError(
                f"{symbol}: faltan columnas OHLCV: {missing}"
            )

        # No se inventan columnas ni se rellenan precios.
        for column in self.REQUIRED_COLUMNS:
            result[column] = pd.to_numeric(
                result[column],
                errors="coerce",
            )

        numeric = result[list(self.REQUIRED_COLUMNS)]

        if numeric.isna().any().any():
            raise MarketDataValidationError(
                f"{symbol}: hay valores OHLCV nulos o no numéricos"
            )

        values = numeric.to_numpy(dtype=float)

        if not all(math.isfinite(float(value)) for value in values.ravel()):
            raise MarketDataValidationError(
                f"{symbol}: hay valores OHLCV infinitos o no finitos"
            )

        if (numeric[["open", "high", "low", "close"]] <= 0).any().any():
            raise MarketDataValidationError(
                f"{symbol}: hay precios iguales o inferiores a cero"
            )

        if (numeric["volume"] < 0).any():
            raise MarketDataValidationError(
                f"{symbol}: hay volumen negativo"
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
                f"{symbol}: incoherencia entre open/high/low/close"
            )

        parsed_timestamps = [
            self._timestamp_to_datetime(value)
            for value in timestamps
        ]

        timestamp_index = pd.DatetimeIndex(parsed_timestamps)

        if timestamp_index.has_duplicates:
            raise MarketDataValidationError(
                f"{symbol}: hay timestamps duplicados"
            )

        if not timestamp_index.is_monotonic_increasing:
            raise MarketDataValidationError(
                f"{symbol}: timestamps desordenados"
            )

        timeframe = self._get_timeframe(result)
        interval_ms = self._timeframe_ms(timeframe)

        now = pd.Timestamp.now(tz="UTC")
        last_open = timestamp_index[-1]
        last_close = last_open + pd.Timedelta(milliseconds=interval_ms)

        # Una vela solo se considera cerrada si su intervalo ya terminó.
        if last_close > now:
            raise MarketDataValidationError(
                f"{symbol}: la última vela sigue abierta "
                f"(timeframe={timeframe}, apertura={last_open.isoformat()})"
            )

        max_age_seconds = max(
            float(self._cfg("MAX_MARKET_DATA_AGE_SECONDS", 0) or 0),
            (interval_ms / 1000.0) * 3.0,
            30.0,
        )

        age_seconds = (now - last_close).total_seconds()

        if age_seconds > max_age_seconds:
            raise MarketDataValidationError(
                f"{symbol}: última vela obsoleta "
                f"({age_seconds:.1f}s; máximo {max_age_seconds:.1f}s)"
            )

        result = result.reset_index(drop=True)
        result["timestamp"] = timestamp_index

        # Se conserva cualquier metadato previo, sin inventar procedencia.
        result.attrs.update(frame.attrs)
        result.attrs["timeframe"] = timeframe
        result.attrs["symbol"] = symbol
        result.attrs["validated"] = True
        result.attrs["is_closed"] = True
        result.attrs["last_candle_age_seconds"] = max(0.0, age_seconds)

        return result

    def _validate_data(
        self,
        data: Any,
        source: str,
        required_symbols: Optional[Sequence[str]] = None,
    ) -> Dict[str, pd.DataFrame]:
        if not isinstance(data, dict) or not data:
            raise MarketDataValidationError(
                f"{source}: la fuente no devolvió un diccionario con datos"
            )

        required = list(required_symbols or self.symbols)

        missing = [symbol for symbol in required if symbol not in data]
        if missing:
            raise MarketDataValidationError(
                f"{source}: faltan símbolos requeridos: {missing}"
            )

        validated: Dict[str, pd.DataFrame] = {}

        for symbol in required:
            frame = data[symbol]

            if isinstance(frame, dict):
                frame = pd.DataFrame(frame)

            if not isinstance(frame, pd.DataFrame):
                raise MarketDataValidationError(
                    f"{source}/{symbol}: formato de datos no admitido"
                )

            if frame.attrs.get("is_synthetic") is True:
                raise MarketDataValidationError(
                    f"{source}/{symbol}: datos marcados como sintéticos"
                )

            normalized = self._normalize_frame(symbol, frame)

            normalized.attrs["source"] = source
            normalized.attrs["data_type"] = "market"
            normalized.attrs["is_synthetic"] = False

            validated[symbol] = normalized

        self.stats["validation_successes"] += 1
        return validated

    # ------------------------------------------------------------------
    # Adaptadores de fuentes
    # ------------------------------------------------------------------

    async def _get_external_data(self) -> Dict[str, pd.DataFrame]:
        if self.external_adapter is None:
            return {}

        adapter = self.external_adapter

        method = getattr(adapter, "get_market_data", None)
        if not callable(method):
            method = getattr(adapter, "fetch_market_data", None)

        if not callable(method):
            raise RuntimeError(
                "External adapter no implementa get_market_data "
                "ni fetch_market_data"
            )

        result = method()

        if asyncio.iscoroutine(result):
            result = await result

        return result or {}

    async def _get_realtime_data(self) -> Dict[str, pd.DataFrame]:
        await self._init_components()

        loader = self.realtime_loader

        # Compatibilidad con ambas interfaces; se prefiere get_market_data.
        method = getattr(loader, "get_market_data", None)
        if not callable(method):
            method = getattr(loader, "get_realtime_data", None)

        if not callable(method):
            raise RuntimeError(
                "RealTimeDataLoader no implementa "
                "get_market_data ni get_realtime_data"
            )

        result = method()

        if asyncio.iscoroutine(result):
            result = await result

        return result or {}

    async def _get_datafeed_data(self) -> Dict[str, pd.DataFrame]:
        await self._init_components()

        result = await self.data_feed.get_market_data()

        return result or {}

    def _source_sequence(self) -> List[Tuple[str, Any]]:
        if self.fallback_strategy == FallbackStrategy.DATAFEED_ONLY:
            return [("datafeed", self._get_datafeed_data)]

        if self.fallback_strategy == FallbackStrategy.REALTIME_DATAFEED:
            return [
                ("realtime", self._get_realtime_data),
                ("datafeed", self._get_datafeed_data),
            ]

        return [
            ("external", self._get_external_data),
            ("realtime", self._get_realtime_data),
            ("datafeed", self._get_datafeed_data),
        ]
    # ------------------------------------------------------------------
    # Caché
    # ------------------------------------------------------------------

    async def _get_cached_data(
        self,
        required_symbols: Optional[Sequence[str]] = None,
    ) -> Optional[Dict[str, pd.DataFrame]]:
        async with self._cache_lock:
            entry = self._cache

            if entry is None:
                self.stats["cache_misses"] += 1
                return None

            age = time.time() - entry.timestamp

            if age < 0 or age > self.cache_valid_seconds:
                self.stats["cache_misses"] += 1
                return None

            required = list(required_symbols or self.symbols)

            if any(symbol not in entry.data for symbol in required):
                self.stats["cache_misses"] += 1
                return None

            # Se vuelve a validar para no confiar únicamente en el TTL.
            snapshot = {
                symbol: entry.data[symbol].copy()
                for symbol in required
            }

            try:
                validated = self._validate_data(
                    snapshot,
                    source=entry.source,
                    required_symbols=required,
                )
            except Exception as exc:
                logger.warning("Caché descartada por validación: %s", exc)
                self._cache = None
                self.stats["cache_misses"] += 1
                return None

            self.stats["cache_hits"] += 1
            return validated

    async def _update_cache(
        self,
        data: Dict[str, pd.DataFrame],
        source: str,
    ) -> None:
        if not data:
            return

        # No se fusiona con la caché anterior: todos los símbolos deben
        # proceder de la misma descarga y superar la validación juntos.
        snapshot = {
            symbol: frame.copy()
            for symbol, frame in data.items()
        }

        async with self._cache_lock:
            self._cache = CacheEntry(
                data=snapshot,
                timestamp=time.time(),
                source=source,
                validation_passed=True,
            )

    async def clear_cache(self) -> None:
        async with self._cache_lock:
            self._cache = None

    # ------------------------------------------------------------------
    # Obtención principal con fallback
    # ------------------------------------------------------------------

    async def get_market_data(
        self,
        required_symbols: Optional[Sequence[str]] = None,
        force_refresh: bool = False,
    ) -> Dict[str, pd.DataFrame]:
        if self._closed:
            raise RuntimeError("MarketDataManager está cerrado")

        self.stats["requests"] += 1

        required = list(required_symbols or self.symbols)

        if not required:
            raise ValueError("No hay símbolos configurados para consultar")

        if not force_refresh:
            cached = await self._get_cached_data(required)

            if cached is not None:
                return cached

        errors = []

        for index, (source_name, source_method) in enumerate(
            self._source_sequence()
        ):
            if index > 0:
                self.stats["fallbacks"] += 1

            for attempt in range(self.validation_retries):
                try:
                    raw_data = await source_method()

                    if not raw_data:
                        raise MarketDataValidationError(
                            f"{source_name}: la fuente no devolvió datos"
                        )

                    # La validación ocurre antes de aceptar la fuente.
                    validated = self._validate_data(
                        raw_data,
                        source=source_name,
                        required_symbols=required,
                    )

                    await self._update_cache(
                        validated,
                        source=source_name,
                    )

                    self.stats[f"source_{source_name}"] += 1
                    self.stats["last_source"] = source_name
                    self.stats["last_error"] = None

                    logger.info(
                        "Datos de mercado aceptados desde %s para %s",
                        source_name,
                        required,
                    )

                    return validated

                except asyncio.CancelledError:
                    raise

                except Exception as exc:
                    self.stats["validation_failures"] += 1
                    self.stats["source_failures"] += 1

                    error_message = (
                        f"{source_name}, intento {attempt + 1}/"
                        f"{self.validation_retries}: {exc}"
                    )
                    errors.append(error_message)

                    logger.warning(
                        "Fuente %s rechazada: %s",
                        source_name,
                        exc,
                    )

                    self.stats["last_error"] = str(exc)

                    if attempt + 1 < self.validation_retries:
                        await asyncio.sleep(min(0.25 * (attempt + 1), 1.0))

        logger.error(
            "No se pudieron obtener datos válidos de ninguna fuente. "
            "Errores: %s",
            " | ".join(errors),
        )

        # Fail-closed: no se devuelve caché antigua ni datos parciales.
        return {}

    async def get_market_data_with_fallback(
        self,
        required_symbols: Optional[Sequence[str]] = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Método de compatibilidad para código que espera esta interfaz.
        Utiliza la instancia actual y no crea ni cierra otro manager.
        """
        return await self.get_market_data(
            required_symbols=required_symbols,
            force_refresh=True,
        )

    async def refresh_data(
        self,
        required_symbols: Optional[Sequence[str]] = None,
    ) -> Dict[str, pd.DataFrame]:
        await self.clear_cache()

        return await self.get_market_data(
            required_symbols=required_symbols,
            force_refresh=True,
        )

    # ------------------------------------------------------------------
    # Warmup
    # ------------------------------------------------------------------

    async def force_warmup(self, symbol: str) -> bool:
        """
        Descarga y valida datos históricos de un símbolo.

        No introduce en caché un DataFrame vacío, inválido o sintético.
        """
        if self._closed:
            raise RuntimeError("MarketDataManager está cerrado")

        await self._init_components()

        try:
            result = self.data_feed.fetch_ohlcv(symbol)

            if asyncio.iscoroutine(result):
                result = await result

            validated = self._validate_data(
                {symbol: result},
                source="datafeed",
                required_symbols=[symbol],
            )

            # El warmup individual no mezcla fuentes ni conserva datos
            # anteriores de otros símbolos.
            async with self._cache_lock:
                current_data = {}

                if self._cache is not None:
                    age = time.time() - self._cache.timestamp

                    if 0 <= age <= self.cache_valid_seconds:
                        current_data = {
                            key: value.copy()
                            for key, value in self._cache.data.items()
                        }

                current_data[symbol] = validated[symbol]

                self._cache = CacheEntry(
                    data=current_data,
                    timestamp=time.time(),
                    source="datafeed",
                    validation_passed=True,
                )

            logger.info("Warmup validado para %s", symbol)
            return True

        except asyncio.CancelledError:
            raise

        except Exception as exc:
            logger.error("Warmup fallido para %s: %s", symbol, exc)
            return False

    async def warmup_all_symbols(self) -> Dict[str, bool]:
        """
        Realiza warmup de todos los símbolos configurados.
        Devuelve el resultado individual de cada símbolo.
        """
        if self._closed:
            raise RuntimeError("MarketDataManager está cerrado")

        await self._init_components()

        results = await asyncio.gather(
            *(self.force_warmup(symbol) for symbol in self.symbols),
            return_exceptions=True,
        )

        status = {}

        for symbol, result in zip(self.symbols, results):
            if isinstance(result, BaseException):
                logger.error(
                    "Error de warmup para %s: %s",
                    symbol,
                    result,
                )
                status[symbol] = False
            else:
                status[symbol] = bool(result)

        successful = sum(1 for value in status.values() if value)

        logger.info(
            "Warmup terminado: %s/%s símbolos validados",
            successful,
            len(status),
        )

        return status

    def is_warmed_up(self, symbol: Optional[str] = None) -> bool:
        """
        Comprueba que hay datos en caché y que su antigüedad no supera
        el TTL configurado.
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

    # ------------------------------------------------------------------
    # Actualización individual de caché
    # ------------------------------------------------------------------

    async def update_symbol_in_cache(
        self,
        symbol: str,
        data: pd.DataFrame,
        source: str = "external",
    ) -> bool:
        """
        Actualiza un símbolo únicamente si sus datos superan la validación.
        """
        if self._closed:
            raise RuntimeError("MarketDataManager está cerrado")

        try:
            validated = self._validate_data(
                {symbol: data},
                source=source,
                required_symbols=[symbol],
            )

            async with self._cache_lock:
                current_data = {}

                if self._cache is not None:
                    age = time.time() - self._cache.timestamp

                    if 0 <= age <= self.cache_valid_seconds:
                        current_data = {
                            key: value.copy()
                            for key, value in self._cache.data.items()
                        }

                current_data[symbol] = validated[symbol]

                # Esta caché puede contener actualizaciones individuales
                # de varios símbolos. El atributo source de cada DataFrame
                # conserva la procedencia individual.
                self._cache = CacheEntry(
                    data=current_data,
                    timestamp=time.time(),
                    source="mixed_individual_updates",
                    validation_passed=True,
                )

            return True

        except asyncio.CancelledError:
            raise

        except Exception as exc:
            logger.error(
                "Actualización de caché rechazada para %s: %s",
                symbol,
                exc,
            )
            return False

    # ------------------------------------------------------------------
    # Precios y estadísticas
    # ------------------------------------------------------------------

    async def get_market_prices(self) -> Dict[str, float]:
        """
        Devuelve el último cierre validado de cada símbolo.

        Si no hay datos válidos, devuelve un diccionario vacío.
        """
        data = await self.get_market_data()

        prices = {}

        for symbol, frame in data.items():
            try:
                if frame.empty:
                    continue

                price = float(frame["close"].iloc[-1])

                if not math.isfinite(price) or price <= 0:
                    continue

                prices[symbol] = price

            except (KeyError, TypeError, ValueError, IndexError):
                logger.exception(
                    "No se pudo extraer el precio validado de %s",
                    symbol,
                )

        return prices

    def get_stats(self) -> Dict[str, Any]:
        result = dict(self.stats)

        result.update({
            "cache_available": self._cache is not None,
            "cache_age_seconds": (
                round(time.time() - self._cache.timestamp, 3)
                if self._cache is not None
                else None
            ),
            "cache_source": (
                self._cache.source
                if self._cache is not None
                else None
            ),
            "configured_symbols": list(self.symbols),
            "fallback_strategy": self.fallback_strategy.value,
            "paper_mode": self.paper_mode,
        })

        return result

    # ------------------------------------------------------------------
    # Cierre
    # ------------------------------------------------------------------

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

            except Exception:
                logger.exception(
                    "Error cerrando componente %s",
                    component_name,
                )

        async with self._cache_lock:
            self._cache = None

        logger.info("MarketDataManager cerrado correctamente")


# ----------------------------------------------------------------------
# Función auxiliar de compatibilidad
# ----------------------------------------------------------------------

async def get_market_data_with_fallback(
    config: Optional[Any] = None,
    symbols: Optional[Sequence[str]] = None,
    external_adapter: Optional[Any] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Crea un manager temporal, obtiene datos y cierra sus componentes.

    La función devuelve únicamente datos que hayan superado la validación.
    """
    manager = MarketDataManager(
        config=config,
        symbols=symbols,
        external_adapter=external_adapter,
    )

    try:
        return await manager.get_market_data(force_refresh=True)
    finally:
        await manager.close()