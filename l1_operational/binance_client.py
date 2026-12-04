
"""Cliente de Binance para HRM: mercado real y ejecución controlada."""

import asyncio
import math
import os
import socket
from collections.abc import Mapping
from dataclasses import is_dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional

import aiohttp

try:
    import ccxt.async_support as ccxt
except ImportError:
    # Los datos públicos REST no necesitan CCXT.
    ccxt = None

from core.logging import logger


class BinanceClient:
    """
    Cliente de Binance para HRM.

    - Obtiene datos públicos reales de Binance, también en PAPER.
    - Consulta balances y gestiona órdenes cuando el modo lo permite.
    - Delega la ejecución PAPER en SimulatedExchangeClient.
    - No genera ni sustituye datos de mercado por valores sintéticos.
    """

    CLAVES_CONFIG_TIPADA = {
        "paper_mode": "PAPER_MODE",
        "use_testnet": "USE_TESTNET",
        "binance_api_key": "BINANCE_API_KEY",
        "binance_api_secret": "BINANCE_API_SECRET",
        "symbols": "SYMBOLS",
    }

    URL_PUBLICA = "https://api.binance.com/api/v3"
    URL_TESTNET = "https://testnet.binance.vision/api/v3"

    TIMEFRAMES_VALIDOS = {
        "1m", "3m", "5m", "15m", "30m",
        "1h", "2h", "4h", "6h", "8h",
        "12h", "1d", "3d", "1w"
    }

    MAX_INTENTOS_HTTP = 3
    MAX_ESPERA_REINTENTO = 10

    def __init__(
        self,
        config_dict: Optional[dict] = None,
        mode: Optional[str] = None,
        simulated_client=None,
    ):
        self.config = self._cargar_configuracion(config_dict)

        self.mode = self._normalizar_modo(mode)
        self.paper_mode = self.mode in {"paper", "simulated"}

        self.simulated_client = simulated_client

        self.exchange = None
        self.public_exchange = None
        self._http_session = None
        self._closed = False
        self._session_lock = asyncio.Lock()

        self._validar_credenciales()
        self._inicializar_exchanges()

        logger.info(
            "BinanceClient inicializado: modo={}, paper={}",
            self.mode,
            self.paper_mode,
        )

    # ------------------------------------------------------------------
    # CONFIGURACIÓN
    # ------------------------------------------------------------------

    @staticmethod
    def _convertir_bool(valor: Any, defecto: bool = False) -> bool:
        if valor is None:
            return defecto

        if isinstance(valor, bool):
            return valor

        if isinstance(valor, (int, float)):
            return bool(valor)

        if isinstance(valor, str):
            normalizado = valor.strip().lower()

            if normalizado in {"true", "1", "yes", "y", "si", "sí", "on"}:
                return True

            if normalizado in {"false", "0", "no", "n", "off", ""}:
                return False

        raise ValueError(f"Valor booleano de configuración no válido: {valor!r}")

    @staticmethod
    def _cargar_configuracion(config_dict: Optional[dict]) -> dict:
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            logger.warning("python-dotenv no está disponible")

        configuracion = {
            "BINANCE_API_KEY": os.getenv("BINANCE_API_KEY", ""),
            "BINANCE_API_SECRET": os.getenv("BINANCE_API_SECRET", ""),
            "USE_TESTNET": BinanceClient._convertir_bool(
                os.getenv("USE_TESTNET", "false")
            ),
            "PAPER_MODE": BinanceClient._convertir_bool(
                os.getenv("PAPER_MODE", "true")
            ),
        }

        externa = BinanceClient._convertir_config_a_diccionario(config_dict)

        # Las claves de configuración explícitas tienen prioridad sobre .env.
        configuracion.update(externa)

        configuracion["PAPER_MODE"] = BinanceClient._convertir_bool(
            configuracion.get("PAPER_MODE"), defecto=True
        )
        configuracion["USE_TESTNET"] = BinanceClient._convertir_bool(
            configuracion.get("USE_TESTNET"), defecto=False
        )

        return configuracion

    @staticmethod
    def _convertir_config_a_diccionario(config_externa: Any) -> dict:
        if config_externa is None:
            return {}

        if isinstance(config_externa, Mapping):
            return dict(config_externa)

        if is_dataclass(config_externa):
            return BinanceClient._extraer_claves_de_config_tipada(
                config_externa
            )

        # Compatibilidad con modelos Pydantic.
        model_dump = getattr(config_externa, "model_dump", None)
        if callable(model_dump):
            resultado = model_dump()
            if isinstance(resultado, Mapping):
                return dict(resultado)

        # Compatibilidad con Pydantic v1.
        dict_method = getattr(config_externa, "dict", None)
        if callable(dict_method):
            resultado = dict_method()
            if isinstance(resultado, Mapping):
                return dict(resultado)

        # Compatibilidad con objetos de configuración simples.
        atributos = BinanceClient._extraer_claves_de_config_tipada(
            config_externa
        )
        if atributos:
            return atributos

        raise TypeError(
            "Configuración de Binance no soportada: "
            f"{type(config_externa).__name__}"
        )

    @staticmethod
    def _extraer_claves_de_config_tipada(config_tipada: Any) -> dict:
        resultado = {}

        for atributo, clave_binance in BinanceClient.CLAVES_CONFIG_TIPADA.items():
            if hasattr(config_tipada, atributo):
                resultado[clave_binance] = getattr(config_tipada, atributo)
            elif hasattr(config_tipada, clave_binance):
                resultado[clave_binance] = getattr(
                    config_tipada, clave_binance
                )

        return resultado

    def _normalizar_modo(self, mode: Optional[str]) -> str:
        if mode:
            modo = mode.strip().lower()
        elif self.config.get("PAPER_MODE", True):
            modo = "paper"
        elif self.config.get("USE_TESTNET", False):
            modo = "testnet"
        else:
            modo = "live"

        modos_validos = {"paper", "simulated", "testnet", "live"}

        if modo not in modos_validos:
            raise ValueError(f"Modo de Binance no válido: {modo}")

        return modo

    def _validar_credenciales(self) -> None:
        if self.paper_mode:
            return

        api_key = self.config.get("BINANCE_API_KEY")
        api_secret = self.config.get("BINANCE_API_SECRET")

        if not api_key or not api_secret:
            raise RuntimeError(
                f"El modo {self.mode} requiere credenciales API. "
                "No se permite cambiar silenciosamente a PAPER."
            )

    def _inicializar_exchanges(self) -> None:
        api_key = self.config.get("BINANCE_API_KEY", "")
        api_secret = self.config.get("BINANCE_API_SECRET", "")

        # PAPER solo necesita endpoints públicos REST.
        if self.paper_mode:
            return

        if ccxt is None:
            raise ImportError(
                "CCXT es necesario para operaciones privadas; "
                "instálalo desde requirements.txt"
            )

        opciones = {
            "apiKey": api_key,
            "secret": api_secret,
            "enableRateLimit": True,
            "timeout": 15000,
            "options": {"defaultType": "spot"},
        }

        self.exchange = ccxt.binance(opciones)

        if self.mode == "testnet":
            self.exchange.set_sandbox_mode(True)

    # ------------------------------------------------------------------
    # CLIENTE SIMULADO
    # ------------------------------------------------------------------

    def _obtener_cliente_simulado(self):
        if self.simulated_client is not None:
            return self.simulated_client

        from l1_operational.simulated_exchange_client import (
            SimulatedExchangeClient,
        )

        cliente = SimulatedExchangeClient._instance

        if cliente is None:
            raise RuntimeError(
                "SimulatedExchangeClient todavía no está inicializado. "
                "Debe inicializarse desde bootstrap con capital configurado."
            )

        self.simulated_client = cliente
        return cliente

    # ------------------------------------------------------------------
    # SESIONES HTTP
    # ------------------------------------------------------------------

    async def _inicializar_sesion_http(self) -> None:
        async with self._session_lock:
            if self._closed:
                raise RuntimeError("BinanceClient está cerrado")

            if (
                self._http_session is not None
                and not self._http_session.closed
            ):
                return

            conector = aiohttp.TCPConnector(
                family=socket.AF_INET,
                ttl_dns_cache=300,
                limit=30,
                enable_cleanup_closed=True,
            )

            timeout = aiohttp.ClientTimeout(
                total=15,
                connect=5,
                sock_read=10,
            )

            self._http_session = aiohttp.ClientSession(
                connector=conector,
                timeout=timeout,
                trust_env=True,
            )

            logger.info("Sesión HTTP pública inicializada")

    async def _asegurar_sesion(self) -> None:
        if self._closed:
            raise RuntimeError("BinanceClient está cerrado")

        if (
            self._http_session is None
            or self._http_session.closed
        ):
            await self._inicializar_sesion_http()

        if self._closed:
            raise RuntimeError("BinanceClient está cerrado")

    async def __aenter__(self):
        await self._asegurar_sesion()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def close(self) -> None:
        async with self._session_lock:
            if self._closed:
                return

            self._closed = True

            if self._http_session and not self._http_session.closed:
                await self._http_session.close()

        if self.exchange is not None:
            try:
                await self.exchange.close()
            except Exception:
                logger.exception("Error cerrando conexión CCXT")

        logger.info("BinanceClient cerrado")

    # ------------------------------------------------------------------
    # VALIDACIONES
    # ------------------------------------------------------------------

    @staticmethod
    def _validar_simbolo(symbol: str) -> str:
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("El símbolo no puede estar vacío")

        return symbol.strip().upper()

    @staticmethod
    def _validar_numero_positivo(
        valor: float,
        nombre: str,
    ) -> float:
        try:
            numero = float(valor)
        except (TypeError, ValueError):
            raise ValueError(f"{nombre} debe ser numérico") from None

        if not math.isfinite(numero) or numero <= 0:
            raise ValueError(f"{nombre} debe ser positivo y finito")

        return numero

    @staticmethod
    def _obtener_espera_reintento(respuesta) -> float:
        """Respeta Retry-After cuando Binance lo proporciona."""
        valor = respuesta.headers.get("Retry-After")

        if valor:
            try:
                return min(
                    max(float(valor), 0.0),
                    BinanceClient.MAX_ESPERA_REINTENTO,
                )
            except ValueError:
                try:
                    fecha = parsedate_to_datetime(valor)
                    if fecha.tzinfo is None:
                        fecha = fecha.replace(tzinfo=timezone.utc)

                    segundos = (
                        fecha - datetime.now(timezone.utc)
                    ).total_seconds()

                    return min(
                        max(segundos, 0.0),
                        BinanceClient.MAX_ESPERA_REINTENTO,
                    )
                except (TypeError, ValueError, OverflowError):
                    pass

        return 1.0

    # ------------------------------------------------------------------
    # PETICIONES PÚBLICAS REST
    # ------------------------------------------------------------------

    async def _solicitud_publica(
        self,
        endpoint: str,
        parametros: dict,
    ):
        """
        Ejecuta una petición pública REST.

        Reintenta errores transitorios de red y respuestas HTTP 5xx.
        No oculta errores de configuración, símbolos inválidos ni bloqueos
        de Binance (HTTP 418/429).
        """
        await self._asegurar_sesion()

        url = f"{self.URL_PUBLICA}/{endpoint.lstrip('/')}"

        for intento in range(self.MAX_INTENTOS_HTTP):
            await self._asegurar_sesion()

            try:
                async with self._http_session.get(
                    url,
                    params=parametros,
                ) as respuesta:

                    if respuesta.status in {418, 429}:
                        contenido = await respuesta.text()
                        raise RuntimeError(
                            f"Binance HTTP {respuesta.status}: "
                            f"{contenido[:300]}"
                        )

                    if respuesta.status >= 500:
                        contenido = await respuesta.text()

                        if intento == self.MAX_INTENTOS_HTTP - 1:
                            raise RuntimeError(
                                f"Binance HTTP {respuesta.status}: "
                                f"{contenido[:300]}"
                            )

                        espera = min(
                            2 ** intento,
                            self.MAX_ESPERA_REINTENTO,
                        )
                        logger.warning(
                            "Binance HTTP {} en {}. Reintento en {} s",
                            respuesta.status,
                            endpoint,
                            espera,
                        )
                        await asyncio.sleep(espera)
                        continue

                    if respuesta.status != 200:
                        contenido = await respuesta.text()
                        raise RuntimeError(
                            f"Binance HTTP {respuesta.status}: "
                            f"{contenido[:300]}"
                        )

                    try:
                        return await respuesta.json()
                    except (aiohttp.ContentTypeError, ValueError) as error:
                        raise RuntimeError(
                            f"Binance devolvió JSON inválido en {endpoint}"
                        ) from error

            except (aiohttp.ClientError, asyncio.TimeoutError):
                if intento == self.MAX_INTENTOS_HTTP - 1:
                    logger.exception(
                        "Falló la petición pública Binance: {}",
                        endpoint,
                    )
                    raise

                espera = min(
                    2 ** intento,
                    self.MAX_ESPERA_REINTENTO,
                )

                logger.warning(
                    "Error de red consultando Binance {}. "
                    "Reintento en {} s",
                    endpoint,
                    espera,
                )
                await asyncio.sleep(espera)

        raise RuntimeError(
            f"No se pudo completar la petición pública: {endpoint}"
        )

    # ------------------------------------------------------------------
    # DATOS DE MERCADO
    # ------------------------------------------------------------------

    async def get_klines(
        self,
        symbol: str,
        timeframe: str = "1m",
        limit: int = 50,
    ) -> list:
        symbol = self._validar_simbolo(symbol)

        if timeframe not in self.TIMEFRAMES_VALIDOS:
            raise ValueError(
                f"Timeframe no soportado: {timeframe}"
            )

        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit debe ser un entero")

        if not 1 <= limit <= 1000:
            raise ValueError("limit debe estar entre 1 y 1000")

        datos = await self._solicitud_publica(
            "klines",
            {
                "symbol": symbol,
                "interval": timeframe,
                "limit": limit,
            },
        )

        if not isinstance(datos, list):
            raise RuntimeError(
                f"Binance devolvió klines con formato inválido para {symbol}"
            )

        # Una vela estándar de Binance contiene 12 campos.
        for indice, vela in enumerate(datos):
            if not isinstance(vela, (list, tuple)) or len(vela) < 12:
                raise RuntimeError(
                    f"Vela OHLCV inválida recibida de Binance "
                    f"({symbol}, posición {indice})"
                )

            try:
                timestamp = int(vela[0])
                open_price = self._validar_numero_positivo(
                    vela[1], "open"
                )
                high_price = self._validar_numero_positivo(
                    vela[2], "high"
                )
                low_price = self._validar_numero_positivo(
                    vela[3], "low"
                )
                close_price = self._validar_numero_positivo(
                    vela[4], "close"
                )
                volume = float(vela[5])

                if timestamp < 0:
                    raise ValueError("timestamp negativo")

                if not math.isfinite(volume) or volume < 0:
                    raise ValueError("volume no válido")

                if high_price < max(open_price, close_price, low_price):
                    raise ValueError("high incoherente")

                if low_price > min(open_price, close_price, high_price):
                    raise ValueError("low incoherente")

            except (TypeError, ValueError, OverflowError) as error:
                raise RuntimeError(
                    f"Binance devolvió una vela inválida para {symbol}: "
                    f"{error}"
                ) from error

        return datos

    async def get_ticker_price(self, symbol: str) -> float:
        symbol = self._validar_simbolo(symbol)

        datos = await self._solicitud_publica(
            "ticker/price",
            {"symbol": symbol},
        )

        if not isinstance(datos, dict) or "price" not in datos:
            raise RuntimeError(
                f"Respuesta de ticker inválida para {symbol}"
            )

        return self._validar_numero_positivo(
            datos["price"],
            "Precio de mercado",
        )

    async def _get_real_price(self, symbol: str) -> float:
        return await self.get_ticker_price(symbol)

    async def _get_real_klines(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> list:
        return await self.get_klines(
            symbol,
            timeframe,
            limit,
        )

    # ------------------------------------------------------------------
    # BALANCES
    # ------------------------------------------------------------------

    async def get_account_balances(self) -> Dict[str, float]:
        if self.paper_mode:
            cliente = self._obtener_cliente_simulado()
            return cliente.get_balances()

        try:
            balance = await self.exchange.fetch_balance()
            resultado = {}

            for tipo in ("free", "used"):
                activos = balance.get(tipo, {})

                for activo, cantidad in activos.items():
                    cantidad = float(cantidad or 0)

                    if not math.isfinite(cantidad):
                        raise RuntimeError(
                            f"Balance no válido recibido para {activo}"
                        )

                    if cantidad > 0:
                        resultado[activo] = (
                            resultado.get(activo, 0.0) + cantidad
                        )

            return resultado

        except Exception:
            logger.exception("Error consultando balances de Binance")
            raise

    # ------------------------------------------------------------------
    # CONTROL DEL CAPITAL SIMULADO
    # ------------------------------------------------------------------

    def force_reset(
        self,
        initial_balances: Optional[Dict[str, float]] = None,
    ) -> None:
        if not self.paper_mode:
            raise RuntimeError(
                "force_reset solamente está permitido en PAPER"
            )

        if initial_balances is None:
            raise ValueError(
                "Es obligatorio indicar los balances iniciales"
            )

        cliente = self._obtener_cliente_simulado()
        cliente.force_reset(initial_balances)

    # ------------------------------------------------------------------
    # ÓRDENES
    # ------------------------------------------------------------------

    async def place_stop_loss_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        stop_price: float,
        limit_price: Optional[float] = None,
    ) -> Dict[str, Any]:

        symbol = self._validar_simbolo(symbol)
        quantity = self._validar_numero_positivo(
            quantity, "quantity"
        )
        stop_price = self._validar_numero_positivo(
            stop_price, "stop_price"
        )

        side = side.lower()

        if side not in {"buy", "sell"}:
            raise ValueError("side debe ser buy o sell")

        if self.paper_mode:
            raise NotImplementedError(
                "Las órdenes stop-loss pendientes requieren un "
                "gestor de órdenes simuladas. No se ejecutarán "
                "como órdenes de mercado."
            )

        if limit_price is not None:
            limit_price = self._validar_numero_positivo(
                limit_price, "limit_price"
            )

            return await self.exchange.create_order(
                symbol,
                "STOP_LOSS_LIMIT",
                side,
                quantity,
                limit_price,
                {
                    "stopPrice": stop_price,
                    "timeInForce": "GTC",
                },
            )

        return await self.exchange.create_order(
            symbol,
            "STOP_LOSS",
            side,
            quantity,
            None,
            {"stopPrice": stop_price},
        )

    async def cancel_order(
        self,
        symbol: str,
        order_id: str,
    ) -> bool:

        symbol = self._validar_simbolo(symbol)

        if not order_id:
            raise ValueError("order_id no puede estar vacío")

        if self.paper_mode:
            return False

        try:
            await self.exchange.cancel_order(order_id, symbol)
            return True

        except ccxt.OrderNotFound:
            return False

        except Exception:
            logger.exception(
                "Error cancelando orden {}",
                order_id,
            )
            raise

    async def get_open_orders(
        self,
        symbol: Optional[str] = None,
    ) -> List[Dict[str, Any]]:

        if self.paper_mode:
            return []

        if symbol is not None:
            symbol = self._validar_simbolo(symbol)

        try:
            return await self.exchange.fetch_open_orders(symbol)

        except Exception:
            logger.exception("Error obteniendo órdenes abiertas")
            raise

    async def place_limit_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        stop_price: Optional[float] = None,
        order_type: str = "LIMIT",
    ) -> Dict[str, Any]:

        symbol = self._validar_simbolo(symbol)
        quantity = self._validar_numero_positivo(
            quantity, "quantity"
        )
        price = self._validar_numero_positivo(
            price, "price"
        )

        side = side.lower()
        order_type = order_type.upper()

        if side not in {"buy", "sell"}:
            raise ValueError("side debe ser buy o sell")

        if order_type not in {"LIMIT", "MARKET"}:
            raise ValueError("Tipo de orden no soportado")

        if self.paper_mode:
            if order_type == "LIMIT":
                raise NotImplementedError(
                    "Las órdenes LIMIT pendientes no están "
                    "implementadas en el simulador."
                )

            cliente = self._obtener_cliente_simulado()

            resultado = cliente.execute_order(
                symbol=symbol,
                side=side.upper(),
                qty=quantity,
                market_price=price,
            )

            return {
                **resultado,
                "status": "filled",
                "simulated": True,
            }

        if order_type == "LIMIT":
            return await self.exchange.create_order(
                symbol,
                "limit",
                side,
                quantity,
                price,
            )

        return await self.exchange.create_order(
            symbol,
            "market",
            side,
            quantity,
        )

    # ------------------------------------------------------------------
    # COMPATIBILIDAD
    # ------------------------------------------------------------------

    def get_market_price(self, symbol: str) -> float:
        """
        Método síncrono obsoleto.

        La obtención de precios debe realizarse mediante
        await get_ticker_price(symbol).

        Nunca devuelve precios aleatorios ni inventados.
        """
        raise RuntimeError(
            "get_market_price() síncrono está obsoleto. "
            "Utiliza await get_ticker_price(symbol)."
        )
