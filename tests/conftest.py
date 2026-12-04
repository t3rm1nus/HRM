import pytest

from api.servicios.servicio_estado_vivo import servicio_estado_vivo
from l1_operational.simulated_exchange_client import SimulatedExchangeClient
from system.state_coordinator import StateCoordinator


@pytest.fixture(autouse=True)
def reiniciar_exchange_antes_y_despues():
    # Aísla el singleton PAPER entre pruebas.
    SimulatedExchangeClient.cleanup()
    yield
    SimulatedExchangeClient.cleanup()


def _aislar_estado_runtime() -> None:
    """El coordinador es un singleton de proceso: ninguna prueba hereda el de otra."""
    StateCoordinator.reset_instance(forzar=True)
    servicio_estado_vivo.registrar_coordinador(None)


@pytest.fixture(autouse=True)
def reiniciar_estado_runtime_antes_y_despues():
    _aislar_estado_runtime()
    yield
    _aislar_estado_runtime()
