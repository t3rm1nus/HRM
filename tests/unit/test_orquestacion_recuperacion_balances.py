"""Pruebas de la detección y recuperación de pérdida de estado del exchange simulado."""
import pytest

from orquestacion import recuperacion_balances as rb


class ClienteFalso:
    """Doble de prueba de un exchange simulado."""

    paper_mode = True

    def __init__(self, balances, con_force_reset: bool = True) -> None:
        self.balances = balances
        self.reseteos = []
        if con_force_reset:
            self.force_reset = self._force_reset

    def _force_reset(self, nuevos) -> None:
        self.reseteos.append(dict(nuevos))

    def get_account_balances(self):
        return self.balances


class CarteraFalsa:
    """Doble de prueba de PortfolioManager."""

    mode = "simulated"

    def __init__(self, cliente, carga_ok: bool = False, portfolio=None) -> None:
        self.client = cliente
        self.portfolio = portfolio if portfolio is not None else {}
        self.carga_ok = carga_ok
        self.guardados = 0

    def load_from_json(self) -> bool:
        if self.carga_ok:
            self.portfolio = {"BTCUSDT": {"position": 0.5}, "ETHUSDT": {"position": 2.0}, "USDT": {"free": 100.0}}
        return self.carga_ok

    def save_to_json(self) -> None:
        self.guardados += 1


class RuntimeFalso:
    def __init__(self, cartera, snapshot=None) -> None:
        self.cartera = cartera
        self.snapshot_inicial = snapshot or {}


CEROS = {"BTC": 0.0, "ETH": 0.0, "USDT": 0.0}


@pytest.mark.asyncio
async def test_balances_con_saldo_no_disparan_recuperacion():
    cliente = ClienteFalso({"BTC": 0.0, "ETH": 0.0, "USDT": 10.0})
    assert await rb.verificar_balances(RuntimeFalso(CarteraFalsa(cliente))) is True
    assert cliente.reseteos == []


@pytest.mark.asyncio
async def test_sin_cliente_paper_no_hace_nada():
    cliente = ClienteFalso(CEROS)
    cliente.paper_mode = False
    assert await rb.verificar_balances(RuntimeFalso(CarteraFalsa(cliente))) is True
    assert cliente.reseteos == []


@pytest.mark.asyncio
async def test_cliente_sin_metodos_de_balance_salta_el_ciclo():
    class ClienteSinBalances:
        paper_mode = True

    assert await rb.verificar_balances(RuntimeFalso(CarteraFalsa(ClienteSinBalances()))) is False


@pytest.mark.asyncio
async def test_recupera_desde_el_perfil_y_sincroniza_el_cliente():
    cliente = ClienteFalso(CEROS)
    cartera = CarteraFalsa(cliente, carga_ok=True)
    await rb.verificar_balances(RuntimeFalso(cartera))
    assert cliente.reseteos == [{"BTC": 0.5, "ETH": 2.0, "USDT": 100.0}]
    assert cartera.guardados == 1


@pytest.mark.asyncio
async def test_sin_perfil_recupera_desde_el_snapshot_inicial():
    cliente = ClienteFalso(CEROS)
    cartera = CarteraFalsa(cliente, carga_ok=False)
    snapshot = {"BTCUSDT": {"position": 1.0}, "ETHUSDT": {"position": 0.0}, "USDT": {"free": 5.0}}
    await rb.verificar_balances(RuntimeFalso(cartera, snapshot))
    assert cliente.reseteos == [{"BTC": 1.0, "ETH": 0.0, "USDT": 5.0}]
    assert cartera.portfolio["USDT"] == {"free": 5.0}


@pytest.mark.asyncio
async def test_sin_perfil_ni_snapshot_usa_balances_de_respaldo():
    cliente = ClienteFalso(CEROS)
    cartera = CarteraFalsa(cliente, carga_ok=False)
    await rb.verificar_balances(RuntimeFalso(cartera, {}))
    assert cliente.reseteos == [{"BTC": 0.01549, "ETH": 0.385, "USDT": 3000.0}]


@pytest.mark.asyncio
async def test_sin_force_reset_la_perdida_de_estado_es_fatal():
    cliente = ClienteFalso(CEROS, con_force_reset=False)
    cartera = CarteraFalsa(cliente, carga_ok=False)
    with pytest.raises(RuntimeError, match="all recovery methods failed"):
        await rb.verificar_balances(RuntimeFalso(cartera, {}))
