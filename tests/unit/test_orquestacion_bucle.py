"""Pruebas del bucle principal, la recuperación de errores y el apagado."""
import asyncio
from types import SimpleNamespace

import pandas as pd
import pytest

from orquestacion import apagado, bucle_principal, recuperacion_ciclo
from orquestacion.modelos import ContadoresAcumulados, EstadoEjecucion
from system.error_recovery_manager import RecoveryActionType


class RecuperacionFalsa:
    """Doble de prueba de ErrorRecoveryManager."""

    def __init__(self, accion: RecoveryActionType) -> None:
        self.accion = accion

    async def handle_cycle_error(self, error, state, cycle_id):
        return SimpleNamespace(action=self.accion, wait_seconds=0.0, recovery_steps_taken=["paso"])


@pytest.fixture
def sin_esperas(monkeypatch):
    async def instantaneo(segundos):
        return None

    monkeypatch.setattr(recuperacion_ciclo.asyncio, "sleep", instantaneo)
    monkeypatch.setattr(bucle_principal.asyncio, "sleep", instantaneo)


@pytest.mark.asyncio
async def test_error_irrecuperable_detiene_el_bucle(sin_esperas):
    runtime = SimpleNamespace(recuperacion_errores=RecuperacionFalsa(RecoveryActionType.SHUTDOWN), estado={})
    assert await recuperacion_ciclo.manejar_error_de_ciclo(runtime, ValueError("x"), 1) is False


@pytest.mark.asyncio
async def test_error_recuperable_continua(sin_esperas):
    runtime = SimpleNamespace(recuperacion_errores=RecuperacionFalsa(RecoveryActionType.RESET_COMPONENT), estado={})
    assert await recuperacion_ciclo.manejar_error_de_ciclo(runtime, ValueError("x"), 1) is True


@pytest.mark.asyncio
async def test_sin_gestor_de_recuperacion_espera_y_continua(sin_esperas):
    runtime = SimpleNamespace(recuperacion_errores=None, estado={})
    assert await recuperacion_ciclo.manejar_error_de_ciclo(runtime, ValueError("x"), 1) is True


@pytest.mark.asyncio
async def test_fallo_en_la_recuperacion_no_rompe_el_bucle(sin_esperas):
    class RecuperacionRota:
        async def handle_cycle_error(self, **kwargs):
            raise RuntimeError("recuperación rota")

    runtime = SimpleNamespace(recuperacion_errores=RecuperacionRota(), estado={})
    assert await recuperacion_ciclo.manejar_error_de_ciclo(runtime, ValueError("x"), 1) is True


@pytest.mark.asyncio
async def test_cadencia_espera_si_el_ciclo_fue_demasiado_rapido(monkeypatch):
    esperas = []

    async def registrar(segundos):
        esperas.append(segundos)

    monkeypatch.setattr(bucle_principal.asyncio, "sleep", registrar)
    await bucle_principal.esperar_cadencia(pd.Timestamp.utcnow())
    assert len(esperas) == 1 and 0 < esperas[0] <= 3.0


@pytest.mark.asyncio
async def test_cadencia_no_espera_si_ya_paso_el_intervalo(monkeypatch):
    esperas = []

    async def registrar(segundos):
        esperas.append(segundos)

    monkeypatch.setattr(bucle_principal.asyncio, "sleep", registrar)
    await bucle_principal.esperar_cadencia(pd.Timestamp.utcnow() - pd.Timedelta(seconds=10))
    assert esperas == []


@pytest.mark.asyncio
async def test_el_bucle_se_detiene_con_el_evento_de_apagado(monkeypatch, sin_esperas):
    evento = asyncio.Event()
    ciclos = []

    async def ciclo_falso(runtime, ciclo_id, acumulados):
        ciclos.append(ciclo_id)
        if ciclo_id == 2:
            evento.set()

    monkeypatch.setattr(bucle_principal, "ejecutar_ciclo", ciclo_falso)
    monkeypatch.setattr(bucle_principal, "marcar_inicio_bucle", lambda runtime: None)
    monkeypatch.setattr(bucle_principal, "SEGUNDOS_POR_CICLO", 0.0)
    await bucle_principal.ejecutar_bucle_principal(SimpleNamespace(), evento)
    assert ciclos == [1, 2]


@pytest.mark.asyncio
async def test_el_bucle_termina_si_el_error_no_es_recuperable(monkeypatch, sin_esperas):
    async def ciclo_roto(runtime, ciclo_id, acumulados):
        raise ValueError("fallo")

    async def irrecuperable(runtime, error, ciclo_id):
        return False

    monkeypatch.setattr(bucle_principal, "ejecutar_ciclo", ciclo_roto)
    monkeypatch.setattr(bucle_principal, "manejar_error_de_ciclo", irrecuperable)
    monkeypatch.setattr(bucle_principal, "marcar_inicio_bucle", lambda runtime: None)
    monkeypatch.setattr(bucle_principal, "SEGUNDOS_POR_CICLO", 0.0)
    await bucle_principal.ejecutar_bucle_principal(SimpleNamespace(), asyncio.Event())


def test_contadores_acumulan_resultados():
    contadores = ContadoresAcumulados()
    resultado = SimpleNamespace(signals_generated=2, orders_executed=1, orders_rejected=3, cooldown_blocked=4)
    contadores.acumular(resultado)
    contadores.acumular(resultado)
    assert (contadores.senales, contadores.ordenes, contadores.rechazadas, contadores.bloqueadas_cooldown) == (4, 2, 6, 8)


@pytest.mark.asyncio
async def test_arranque_rechazado_no_ejecuta_el_apagado(monkeypatch):
    llamadas = []

    async def shutdown_espia():
        llamadas.append("shutdown")

    monkeypatch.setattr(apagado, "shutdown", shutdown_espia)
    await apagado.apagar_runtime(EstadoEjecucion(arranque_rechazado=True))
    assert llamadas == []


def test_interrupcion_guarda_la_cartera():
    class CarteraFalsa:
        guardada = False

        def save_to_json(self):
            self.guardada = True

    cartera = CarteraFalsa()
    apagado.guardar_cartera_al_interrumpir(EstadoEjecucion(runtime=SimpleNamespace(cartera=cartera)))
    assert cartera.guardada is True


def test_interrupcion_sin_runtime_no_falla():
    apagado.guardar_cartera_al_interrumpir(EstadoEjecucion())


@pytest.mark.asyncio
async def test_el_bucle_omite_el_ciclo_pendiente_si_el_apagado_llega_durante_la_espera(monkeypatch):
    evento = asyncio.Event()
    ciclos = []

    async def espera_que_recibe_el_apagado(ultimo_ciclo):
        evento.set()
        return pd.Timestamp.utcnow()

    async def ciclo_falso(runtime, ciclo_id, acumulados):
        ciclos.append(ciclo_id)

    monkeypatch.setattr(bucle_principal, "esperar_cadencia", espera_que_recibe_el_apagado)
    monkeypatch.setattr(bucle_principal, "ejecutar_ciclo", ciclo_falso)
    monkeypatch.setattr(bucle_principal, "marcar_inicio_bucle", lambda runtime: None)
    await bucle_principal.ejecutar_bucle_principal(SimpleNamespace(), evento)
    assert ciclos == []
