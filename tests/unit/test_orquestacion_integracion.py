"""Integración del cableado entre módulos de orquestación.

Todos los componentes pesados (exchange, gestores, pipeline) son dobles de prueba: aquí se
verifica el ensamblado y el flujo entre módulos, no el comportamiento de trading real.
"""
import asyncio
from types import SimpleNamespace

import pandas as pd
import pytest

from orquestacion import (
    arranque, bucle_principal, ciclo_trading, componentes_base,
    ensamblado, gestor_mercado, pipeline, recuperacion_ciclo, registro_ciclo,
)


class EspiaEstadoVivo:
    """Doble de prueba del servicio de estado vivo: registra las llamadas recibidas."""

    def __init__(self) -> None:
        self.llamadas = []

    def __getattr__(self, nombre):
        def registrar(*argumentos, **kwargs):
            self.llamadas.append(nombre)
            if nombre == "notificar_ciclo":
                return asyncio.sleep(0)
        return registrar


class MercadoFalso:
    """Doble de prueba de MarketDataManager."""

    def __init__(self, symbols=None, fallback_enabled=True) -> None:
        self.datos = {"BTCUSDT": pd.DataFrame({"close": [100.0]}), "ETHUSDT": pd.DataFrame({"close": [10.0]})}

    async def get_data_with_fallback(self):
        return self.datos

    async def warmup_all_symbols(self, timeframe, limit):
        return True


class ClienteSimuladoFalso:
    """Doble de prueba del exchange simulado."""

    def get_balances(self):
        return {"USDT": 50.0}


class CarteraFalsa:
    """Doble de prueba de PortfolioManager."""

    mode = "simulated"
    client = None

    def __init__(self, exchange_client=None, market_data_manager=None, mode="simulated") -> None:
        self.portfolio = {}
        self.market_data_manager = market_data_manager
        self.guardados = 0
        self.navs = []

    async def sync_from_exchange_async(self, cliente) -> bool:
        return True

    async def update_nav_async(self, precios) -> None:
        self.navs.append(precios)

    def get_portfolio_state(self) -> dict:
        return {"USDT": {"free": 50.0}}

    def save_to_json(self) -> None:
        self.guardados += 1


class GestorOrdenesFalso:
    """Doble de prueba de OrderManager."""

    def __init__(self, coordinador, cartera, mode, simulated_client) -> None:
        self.simulated_client = simulated_client
        self.portfolio_manager = None

    def set_portfolio_manager(self, cartera) -> None:
        self.portfolio_manager = cartera


class PipelineFalso:
    """Doble de prueba de TradingPipelineManager."""

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.ciclos = []

    async def process_trading_cycle(self, state, market_data, cycle_id):
        self.ciclos.append(cycle_id)
        return SimpleNamespace(
            portfolio_value=1000.0, signals_generated=1, orders_executed=1, orders_rejected=0,
            cooldown_blocked=0, l3_regime="neutral",
        )

    def get_cycle_context(self):
        return {}


class CoordinadorFalso:
    def get_state(self, clave):
        return {"market_data": {}, "l3_output": {"regime": "bull"}}


@pytest.fixture
def entorno(monkeypatch):
    espia = EspiaEstadoVivo()
    for modulo in (ciclo_trading, bucle_principal, recuperacion_ciclo):
        monkeypatch.setattr(modulo, "servicio_estado_vivo", espia)
    monkeypatch.setattr(componentes_base, "bootstrap_simulated_exchange", lambda config: ClienteSimuladoFalso())
    monkeypatch.setattr(componentes_base, "SystemBootstrap", lambda: SimpleNamespace(
        initialize_system=lambda: SimpleNamespace(components={})))
    monkeypatch.setattr(componentes_base, "BinanceClient", lambda: object())
    monkeypatch.setattr(componentes_base, "PortfolioManager", CarteraFalsa)
    monkeypatch.setattr(componentes_base, "OrderManager", GestorOrdenesFalso)
    monkeypatch.setattr(componentes_base, "L2TacticProcessor", lambda: "procesador_l2")
    monkeypatch.setattr(gestor_mercado, "MarketDataManager", MercadoFalso)
    monkeypatch.setattr(pipeline, "TradingPipelineManager", PipelineFalso)
    monkeypatch.setattr(pipeline, "ExecutionGateway", lambda cartera, ordenes: "gateway")
    monkeypatch.setattr(pipeline, "PositionRotator", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(pipeline, "AutoRebalancer", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(pipeline, "ErrorRecoveryManager", lambda: "recuperacion")
    monkeypatch.setattr(ensamblado, "iniciar_captura_orderflow", lambda: asyncio.sleep(0))
    monkeypatch.setattr(arranque, "integrar_auto_aprendizaje", lambda runtime: asyncio.sleep(0))
    monkeypatch.setattr(arranque, "enforce_fundamental_rule", lambda: None)
    monkeypatch.setattr(registro_ciclo, "log_portfolio_comparison", lambda **kw: asyncio.sleep(0))
    return espia


@pytest.mark.asyncio
async def test_ensamblado_conecta_todos_los_componentes(entorno):
    runtime = await ensamblado.ensamblar_runtime(CoordinadorFalso(), "simulated")
    assert runtime.cartera.market_data_manager is runtime.gestor_mercado
    assert runtime.gestor_ordenes.portfolio_manager is runtime.cartera
    assert runtime.pipeline.kwargs["execution_gateway"] == "gateway"
    assert runtime.pipeline.kwargs["order_manager"] is runtime.gestor_ordenes
    assert runtime.pipeline.kwargs["mode"] == "simulated"
    assert runtime.rotador.mode == "simulated"
    assert runtime.estado["l3_output"] == {"regime": "bull"}
    assert runtime.generador_orderflow is None


@pytest.mark.asyncio
async def test_arranque_y_dos_ciclos_de_extremo_a_extremo(entorno, monkeypatch):
    runtime = await arranque.preparar_runtime(CoordinadorFalso(), "simulated")
    assert runtime is not None
    assert runtime.snapshot_inicial == {"USDT": {"free": 50.0}}
    assert runtime.cartera.guardados == 1

    evento = asyncio.Event()
    original = runtime.pipeline.process_trading_cycle

    async def con_parada(state, market_data, cycle_id):
        if cycle_id == 2:
            evento.set()
        return await original(state, market_data, cycle_id)

    runtime.pipeline.process_trading_cycle = con_parada
    monkeypatch.setattr(bucle_principal, "SEGUNDOS_POR_CICLO", 0.0)
    await bucle_principal.ejecutar_bucle_principal(runtime, evento)

    assert runtime.pipeline.ciclos == [1, 2]
    assert runtime.cartera.navs, "tras ejecutar órdenes se debe actualizar el NAV"
    assert entorno.llamadas.count("registrar_inicio_ciclo") == 2
    assert entorno.llamadas.count("notificar_ciclo") == 2
    assert "registrar_inicio_bucle" in entorno.llamadas


@pytest.mark.asyncio
async def test_sin_datos_de_mercado_el_arranque_se_aborta(entorno, monkeypatch):
    async def sin_datos(gestor):
        return None

    monkeypatch.setattr(arranque, "asegurar_datos_mercado", sin_datos)
    assert await arranque.preparar_runtime(CoordinadorFalso(), "simulated") is None
