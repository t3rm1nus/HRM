"""Pruebas de estado inicial, inyección, despliegue y datos de mercado del arranque."""
import pytest

from orquestacion import despliegue_inicial, estado_inicial, gestor_mercado, inyeccion_cartera


class GestorOrdenesFalso:
    """Doble de prueba de OrderManager."""

    def __init__(self) -> None:
        self.ordenes_ejecutadas = []

    async def execute_orders(self, ordenes):
        self.ordenes_ejecutadas.extend(ordenes)
        return ordenes


class CarteraFalsa:
    """Doble de prueba de PortfolioManager."""

    def __init__(self) -> None:
        self.actualizaciones = []

    async def update_from_orders_async(self, ordenes) -> None:
        self.actualizaciones.append(ordenes)


class RotadorFalso:
    """Doble de prueba de PositionRotator."""

    def __init__(self, bootstrap, inicial) -> None:
        self.bootstrap = bootstrap
        self.inicial = inicial

    async def calculate_bootstrap_deployment(self, datos):
        return self.bootstrap

    async def calculate_initial_deployment(self, datos):
        return self.inicial


class PipelineFalso:
    """Doble de prueba de TradingPipelineManager."""

    def __init__(self) -> None:
        self.ciclos_marcados = []

    def mark_bootstrap_completed(self, current_cycle: int) -> None:
        self.ciclos_marcados.append(current_cycle)


class RuntimeFalso:
    def __init__(self, rotador) -> None:
        self.rotador = rotador
        self.gestor_ordenes = GestorOrdenesFalso()
        self.cartera = CarteraFalsa()
        self.pipeline = PipelineFalso()


@pytest.fixture
def datos_validos(monkeypatch):
    monkeypatch.setattr(despliegue_inicial, "validate_market_data", lambda datos: True)


@pytest.mark.asyncio
async def test_despliegue_bootstrap_ejecuta_y_marca_el_pipeline(datos_validos):
    runtime = RuntimeFalso(RotadorFalso(["compra"], ["otra"]))
    assert await despliegue_inicial.desplegar_posiciones_iniciales(runtime, {"BTCUSDT": 1}) is True
    assert runtime.gestor_ordenes.ordenes_ejecutadas == ["compra"]
    assert runtime.pipeline.ciclos_marcados == [0]


@pytest.mark.asyncio
async def test_despliegue_inicial_se_usa_si_no_hay_bootstrap(datos_validos):
    runtime = RuntimeFalso(RotadorFalso([], ["otra"]))
    assert await despliegue_inicial.desplegar_posiciones_iniciales(runtime, {"BTCUSDT": 1}) is True
    assert runtime.gestor_ordenes.ordenes_ejecutadas == ["otra"]


@pytest.mark.asyncio
async def test_sin_ordenes_no_se_marca_el_bootstrap(datos_validos):
    runtime = RuntimeFalso(RotadorFalso([], []))
    assert await despliegue_inicial.desplegar_posiciones_iniciales(runtime, {"BTCUSDT": 1}) is False
    assert runtime.pipeline.ciclos_marcados == []


@pytest.mark.asyncio
async def test_datos_invalidos_no_despliegan(monkeypatch):
    monkeypatch.setattr(despliegue_inicial, "validate_market_data", lambda datos: False)
    runtime = RuntimeFalso(RotadorFalso(["compra"], []))
    assert await despliegue_inicial.desplegar_posiciones_iniciales(runtime, {}) is False
    assert runtime.gestor_ordenes.ordenes_ejecutadas == []


@pytest.mark.asyncio
async def test_error_en_el_despliegue_no_detiene_el_arranque(datos_validos):
    class RotadorRoto(RotadorFalso):
        async def calculate_bootstrap_deployment(self, datos):
            raise ValueError("fallo simulado")

    runtime = RuntimeFalso(RotadorRoto([], []))
    assert await despliegue_inicial.desplegar_posiciones_iniciales(runtime, {"BTCUSDT": 1}) is False


def test_l3_desactivado_fuerza_salida_desactivada(monkeypatch):
    monkeypatch.setattr(estado_inicial, "APAGAR_L3", True)
    estado = {"l3_output": {"regime": "bull"}}
    estado_inicial.asignar_salida_l3(estado, {})
    assert estado["l3_output"]["regime"] == "disabled"
    assert estado["l3_output"]["signal"] == "hold"


def test_l3_activo_conserva_la_salida_existente(monkeypatch):
    monkeypatch.setattr(estado_inicial, "APAGAR_L3", False)
    estado = {"l3_output": {"regime": "bull"}}
    estado_inicial.asignar_salida_l3(estado, {})
    assert estado["l3_output"] == {"regime": "bull"}


def test_salida_l3_vacia_se_sustituye_por_neutral():
    estado = {"l3_output": {}}
    estado_inicial.asegurar_salida_l3_no_vacia(estado)
    assert estado["l3_output"]["regime"] == "neutral"
    assert estado["l3_output"]["confidence"] == 0.5


def test_estado_de_respaldo_si_falla_el_coordinador():
    class CoordinadorRoto:
        def get_state(self, clave):
            raise RuntimeError("sin estado")

    estado = estado_inicial.obtener_estado_inicial(CoordinadorRoto())
    assert estado["l3_output"]["strategy_type"] == "fallback"
    assert estado["market_data"] == {}


def test_inyeccion_prefiere_set_portfolio_manager():
    class Gestor:
        cartera = None

        def set_portfolio_manager(self, cartera):
            self.cartera = cartera

    gestor = Gestor()
    assert inyeccion_cartera.inyectar_cartera_en_gestor_ordenes(gestor, "cartera") is True
    assert gestor.cartera == "cartera"


def test_inyeccion_usa_atributo_si_el_metodo_falla():
    class Gestor:
        def set_portfolio_manager(self, cartera):
            raise RuntimeError("falla")

    gestor = Gestor()
    assert inyeccion_cartera.inyectar_cartera_en_gestor_ordenes(gestor, "cartera") is True
    assert gestor.portfolio_manager == "cartera"


class GestorMercadoFalso:
    """Doble de prueba de MarketDataManager con respuestas programadas."""

    def __init__(self, general: bool, por_simbolo: dict, datos: list) -> None:
        self.general = general
        self.por_simbolo = por_simbolo
        self.datos = list(datos)
        self.simbolos_calentados = []

    async def warmup_all_symbols(self, timeframe, limit):
        return self.general

    async def force_warmup(self, symbol, timeframe, limit):
        self.simbolos_calentados.append(symbol)
        return self.por_simbolo.get(symbol, False)

    async def get_data_with_fallback(self):
        return self.datos.pop(0) if self.datos else {}


@pytest.fixture
def sin_esperas(monkeypatch):
    async def instantaneo(segundos):
        return None

    monkeypatch.setattr(gestor_mercado.asyncio, "sleep", instantaneo)


@pytest.mark.asyncio
async def test_warmup_general_no_prueba_simbolos():
    gestor = GestorMercadoFalso(True, {}, [])
    assert await gestor_mercado.calentar_datos_mercado(gestor) is True
    assert gestor.simbolos_calentados == []


@pytest.mark.asyncio
async def test_warmup_cae_a_btc_y_luego_eth():
    gestor = GestorMercadoFalso(False, {"ETHUSDT": True}, [])
    assert await gestor_mercado.calentar_datos_mercado(gestor) is True
    assert gestor.simbolos_calentados == ["BTCUSDT", "ETHUSDT"]


@pytest.mark.asyncio
async def test_sin_datos_tras_reintento_fallido_aborta(sin_esperas):
    gestor = GestorMercadoFalso(False, {}, [{}, {}])
    assert await gestor_mercado.asegurar_datos_mercado(gestor) is None


@pytest.mark.asyncio
async def test_reintento_exitoso_devuelve_los_datos(sin_esperas):
    gestor = GestorMercadoFalso(False, {"BTCUSDT": True}, [{}, {"BTCUSDT": 1}])
    datos = await gestor_mercado.asegurar_datos_mercado(gestor)
    assert datos == {"BTCUSDT": 1}
