"""Pruebas de ciclo de vida, concurrencia y consulta de estado vía API de HRM (Fase 2)."""
import threading

import httpx
import pytest

from api.app import app
from api.servicios.servicio_estado_vivo import ServicioEstadoVivo, servicio_estado_vivo
from system.estados_runtime import CicloEnCurso, TransicionNoPermitida
from system.state_coordinator import StateCoordinator

HILOS_CONCURRENTES = 16


class RelojFalso:
    def __init__(self) -> None:
        self.valor = 100.0

    def __call__(self) -> float:
        return self.valor

    def avanzar(self, segundos: float) -> None:
        self.valor += segundos


class EventosFalsos:
    async def publicar(self, *args, **kwargs) -> int:
        return 0


@pytest.fixture
def reloj():
    return RelojFalso()


@pytest.fixture
def coordinador(reloj):
    return StateCoordinator(mode="simulated", reloj_monotonico=reloj)


@pytest.fixture
def servicio(coordinador, reloj):
    return ServicioEstadoVivo(EventosFalsos(), reloj=reloj, coordinador=coordinador)


@pytest.fixture
def api_conectada(coordinador):
    """La app real de producción leyendo el mismo coordinador que el runtime."""
    servicio_estado_vivo.registrar_coordinador(coordinador)
    return app


async def consultar_estado_api(aplicacion) -> dict:
    transporte = httpx.ASGITransport(app=aplicacion)
    async with httpx.AsyncClient(transport=transporte, base_url="http://hrm") as cliente:
        respuesta = await cliente.get("/status")
    assert respuesta.status_code == 200
    return respuesta.json()


def estados_del_historial(coordinador: StateCoordinator) -> list:
    return [evento["state"] for evento in coordinador.obtener_estado_runtime()["history"]]


# --- Arranque -------------------------------------------------------------

def test_arranque_no_publica_running_hasta_inicio_de_ciclo(coordinador, servicio):
    assert coordinador.iniciar_arranque("prueba", "test")
    servicio.registrar_inicio_bucle()
    estado = servicio.obtener_estado_sistema()
    assert estado["runtime_state"] == "STARTING"
    assert estado["status"] == "starting"
    assert estado["trading_active"] is False

    servicio.registrar_inicio_ciclo(1)
    estado = servicio.obtener_estado_sistema()
    assert estado["runtime_state"] == "RUNNING"
    assert estado["status"] == "running"
    assert estado["trading_active"] is True


def test_runtime_recien_creado_esta_en_stopped_y_no_activo(servicio):
    estado = servicio.obtener_estado_sistema()
    assert estado["runtime_state"] == "STOPPED"
    assert estado["status"] == "stopped"
    assert estado["trading_active"] is False


def test_running_sin_ciclo_reciente_no_se_declara_trading_activo(coordinador, servicio, reloj):
    coordinador.iniciar_arranque("prueba", "test")
    servicio.registrar_inicio_ciclo(1)
    servicio.registrar_ciclo(1)
    assert servicio.obtener_estado_sistema()["trading_active"] is True
    reloj.avanzar(3600)
    estado = servicio.obtener_estado_sistema()
    assert estado["runtime_state"] == "RUNNING"
    assert estado["trading_active"] is False


# --- Parada ---------------------------------------------------------------

def test_parada_ordenada_pasa_por_stopping_y_stopped(coordinador, servicio):
    coordinador.iniciar_arranque("prueba", "test")
    servicio.registrar_inicio_ciclo(1)
    servicio.registrar_ciclo(1)
    servicio.registrar_parada()
    assert coordinador.obtener_estado_runtime()["state"] == "STOPPING"
    assert not servicio.obtener_estado_sistema()["trading_active"]
    servicio.confirmar_parada()
    assert coordinador.obtener_estado_runtime()["state"] == "STOPPED"
    assert estados_del_historial(coordinador) == ["STARTING", "RUNNING", "STOPPING", "STOPPED"]


def test_parada_repetida_es_idempotente(coordinador):
    coordinador.iniciar_arranque("prueba", "test")
    assert coordinador.iniciar_parada("primera", "test") is True
    assert coordinador.iniciar_parada("segunda", "test") is False
    coordinador.finalizar_parada()
    coordinador.finalizar_parada()
    assert estados_del_historial(coordinador) == ["STARTING", "STOPPING", "STOPPED"]


def test_parada_durante_operacion_bloquea_siguientes_ciclos(coordinador):
    coordinador.iniciar_arranque("arranque", "test")
    coordinador.iniciar_ciclo(1, "runtime")
    coordinador.iniciar_parada("Ctrl+C", "signal_handler")
    estado = coordinador.obtener_estado_runtime()
    assert estado["state"] == "STOPPING"
    assert estado["cycle_in_progress"] is True, "el ciclo sigue abierto hasta que termine de verdad"
    with pytest.raises(TransicionNoPermitida):
        coordinador.iniciar_ciclo(2, "runtime")

    coordinador.registrar_ciclo_completado(1, "runtime")
    assert coordinador.obtener_estado_runtime()["state"] == "STOPPING"
    coordinador.finalizar_parada()
    estado = coordinador.obtener_estado_runtime()
    assert estado["state"] == "STOPPED"
    assert estado["cycle_in_progress"] is False
    assert estado["trading_active"] is False


# --- Reinicio -------------------------------------------------------------

def test_reinicio_desde_stopped_reinicia_contadores(coordinador, servicio):
    coordinador.iniciar_arranque("primero", "test")
    servicio.registrar_inicio_ciclo(1)
    servicio.registrar_ciclo(1)
    servicio.registrar_parada()
    servicio.confirmar_parada()
    assert coordinador.obtener_estado_runtime()["cycle_count"] == 1, "tras parar se conserva el último dato"

    assert coordinador.iniciar_arranque("segundo", "test")
    estado = coordinador.obtener_estado_runtime()
    assert estado["state"] == "STARTING"
    assert estado["cycle_count"] == 0
    assert estado["last_error"] is None


def test_reinicio_tras_fallo_fatal(coordinador):
    coordinador.iniciar_arranque("primero", "test")
    coordinador.registrar_fallo(RuntimeError("caído"), "test")
    assert coordinador.iniciar_arranque("reintento", "test") is True
    assert estados_del_historial(coordinador) == ["STARTING", "ERROR", "STARTING"]


# --- Errores --------------------------------------------------------------

def test_error_durante_arranque_publica_error_y_permite_reintento(coordinador):
    assert coordinador.iniciar_arranque("arranque", "test")
    coordinador.registrar_fallo(RuntimeError("bootstrap roto"), "bootstrap")
    estado = coordinador.obtener_estado_runtime()
    assert estado["state"] == "ERROR"
    assert estado["recoverable"] is False
    assert estado["trading_active"] is False
    assert estado["last_error"] == "bootstrap roto"
    assert estado["component"] == "bootstrap"
    assert coordinador.iniciar_arranque("reintento", "test")


def test_fallo_fatal_sobrevive_al_apagado_y_sigue_visible(coordinador):
    coordinador.iniciar_arranque("arranque", "test")
    coordinador.registrar_fallo(RuntimeError("fatal"), "main")
    assert coordinador.iniciar_parada("limpieza", "main") is False
    coordinador.finalizar_parada("Shutdown completado", "main")
    estado = coordinador.obtener_estado_runtime()
    assert estado["state"] == "ERROR"
    assert estado["last_error"] == "fatal"
    assert estado["started_monotonic"] is None, "ya no hay actividad viva que medir"


def test_error_durante_ciclo_publica_error_recuperable_y_se_recupera(coordinador):
    coordinador.iniciar_arranque("arranque", "test")
    coordinador.iniciar_ciclo(1, "runtime")
    coordinador.registrar_error_ciclo(RuntimeError("fallo ciclo"), 1, "runtime")
    estado = coordinador.obtener_estado_runtime()
    assert estado["state"] == "ERROR"
    assert estado["recoverable"] is True
    assert estado["trading_active"] is False
    assert estado["cycle_in_progress"] is False

    coordinador.iniciar_ciclo(2, "runtime")
    assert coordinador.obtener_estado_runtime()["state"] == "ERROR", "RUNNING exige un ciclo completado con éxito"
    coordinador.registrar_ciclo_completado(2, "runtime")
    estado = coordinador.obtener_estado_runtime()
    assert estado["state"] == "RUNNING"
    assert estado["cycle_count"] == 2


def test_errores_repetidos_no_inundan_el_historial(coordinador):
    coordinador.iniciar_arranque("arranque", "test")
    coordinador.iniciar_ciclo(1, "runtime")
    for numero in range(1, 21):
        coordinador.registrar_error_ciclo(RuntimeError(f"fallo {numero}"), numero, "runtime")
        coordinador.iniciar_ciclo(numero + 1, "runtime")
    assert estados_del_historial(coordinador) == ["STARTING", "RUNNING", "ERROR"]


def test_un_ciclo_omitido_no_recupera_ni_deja_ciclo_abierto(coordinador):
    coordinador.iniciar_arranque("arranque", "test")
    coordinador.iniciar_ciclo(1, "runtime")
    coordinador.registrar_error_ciclo(RuntimeError("fallo"), 1, "runtime")
    coordinador.iniciar_ciclo(2, "runtime")
    assert coordinador.omitir_ciclo(2, "sin datos") is True
    estado = coordinador.obtener_estado_runtime()
    assert estado["state"] == "ERROR"
    assert estado["cycle_in_progress"] is False
    assert coordinador.omitir_ciclo(2, "ya cerrado") is False


# --- Doble solicitud y ciclos simultáneos ---------------------------------

def test_segundo_arranque_secuencial_es_rechazado(coordinador):
    assert coordinador.iniciar_arranque("primero", "test") is True
    assert coordinador.iniciar_arranque("segundo", "test") is False
    assert estados_del_historial(coordinador) == ["STARTING"]


def test_doble_solicitud_concurrente_solo_adquiere_un_runtime(coordinador):
    barrera = threading.Barrier(HILOS_CONCURRENTES)
    resultados = []
    bloqueo = threading.Lock()

    def solicitar() -> None:
        barrera.wait()
        resultado = coordinador.iniciar_arranque("concurrente", "test")
        with bloqueo:
            resultados.append(resultado)

    hilos = [threading.Thread(target=solicitar) for _ in range(HILOS_CONCURRENTES)]
    for hilo in hilos:
        hilo.start()
    for hilo in hilos:
        hilo.join()
    assert resultados.count(True) == 1
    assert resultados.count(False) == HILOS_CONCURRENTES - 1
    assert estados_del_historial(coordinador) == ["STARTING"]


def test_no_se_pueden_abrir_dos_ciclos_a_la_vez(coordinador):
    coordinador.iniciar_arranque("arranque", "test")
    coordinador.iniciar_ciclo(1, "runtime")
    with pytest.raises(CicloEnCurso):
        coordinador.iniciar_ciclo(2, "runtime")
    assert coordinador.obtener_estado_runtime()["cycle_in_progress"] is True


def test_apertura_concurrente_de_ciclos_solo_admite_uno(coordinador):
    coordinador.iniciar_arranque("arranque", "test")
    barrera = threading.Barrier(HILOS_CONCURRENTES)
    aceptados = []
    bloqueo = threading.Lock()

    def abrir(numero: int) -> None:
        barrera.wait()
        try:
            coordinador.iniciar_ciclo(numero, "runtime")
            resultado = True
        except CicloEnCurso:
            resultado = False
        with bloqueo:
            aceptados.append(resultado)

    hilos = [threading.Thread(target=abrir, args=(n,)) for n in range(HILOS_CONCURRENTES)]
    for hilo in hilos:
        hilo.start()
    for hilo in hilos:
        hilo.join()
    assert aceptados.count(True) == 1


def test_completar_un_ciclo_inexistente_se_rechaza(coordinador):
    coordinador.iniciar_arranque("arranque", "test")
    with pytest.raises(TransicionNoPermitida):
        coordinador.registrar_ciclo_completado(1, "runtime")


# --- Consulta desde la API --------------------------------------------------

@pytest.mark.asyncio
async def test_api_y_runtime_muestran_el_mismo_estado_en_todo_el_ciclo(coordinador, api_conectada):
    observados = []

    async def comprobar() -> None:
        respuesta = await consultar_estado_api(api_conectada)
        assert respuesta["runtime_state"] == coordinador.obtener_estado_runtime()["state"]
        observados.append(respuesta["runtime_state"])

    await comprobar()
    coordinador.iniciar_arranque("api test", "test")
    await comprobar()
    coordinador.iniciar_ciclo(1, "test")
    await comprobar()
    coordinador.registrar_ciclo_completado(1, "test")
    coordinador.pausar("mantenimiento", "test")
    await comprobar()
    coordinador.iniciar_parada("fin", "test")
    await comprobar()
    coordinador.finalizar_parada()
    await comprobar()
    assert observados == ["STOPPED", "STARTING", "RUNNING", "PAUSED", "STOPPING", "STOPPED"]


@pytest.mark.asyncio
async def test_api_refleja_un_fallo_con_motivo_y_componente(coordinador, api_conectada):
    coordinador.iniciar_arranque("api test", "test")
    coordinador.registrar_fallo(RuntimeError("sin modelo L2"), "bootstrap")
    respuesta = await consultar_estado_api(api_conectada)
    assert respuesta["status"] == "error"
    assert respuesta["runtime_state"] == "ERROR"
    assert respuesta["trading_active"] is False
    assert respuesta["last_error"] == "sin modelo L2"
    assert respuesta["component"] == "bootstrap"
    assert "sin modelo L2" in respuesta["reason"]


@pytest.mark.asyncio
async def test_consultar_la_api_no_altera_el_runtime(coordinador, api_conectada):
    coordinador.iniciar_arranque("api test", "test")
    coordinador.iniciar_ciclo(1, "test")
    antes = coordinador.obtener_estado_runtime()
    for _ in range(5):
        await consultar_estado_api(api_conectada)
    despues = coordinador.obtener_estado_runtime()
    assert despues["sequence"] == antes["sequence"]
    assert despues["history"] == antes["history"]
    assert despues["state"] == antes["state"] == "RUNNING"
    assert despues["cycle_in_progress"] is True


def test_modificar_la_instantanea_no_modifica_el_estado(coordinador):
    coordinador.iniciar_arranque("arranque", "test")
    instantanea = coordinador.obtener_estado_runtime()
    instantanea["state"] = "RUNNING"
    instantanea["history"].clear()
    real = coordinador.obtener_estado_runtime()
    assert real["state"] == "STARTING"
    assert len(real["history"]) == 1


# --- Historial ----------------------------------------------------------------

def test_historial_registra_fecha_motivo_y_componente(coordinador):
    coordinador.iniciar_arranque("arranque", "bootstrap")
    coordinador.iniciar_ciclo(1, "main")
    evento = coordinador.obtener_estado_runtime()["history"][-1]
    assert evento["timestamp"]
    assert evento["reason"] == "Comienza el ciclo operativo 1"
    assert evento["component"] == "main"
    assert evento["state"] == "RUNNING"
    assert evento["previous_state"] == "STARTING"


def test_el_historial_solo_guarda_transiciones_no_cada_ciclo(coordinador):
    coordinador.iniciar_arranque("arranque", "test")
    for numero in range(1, 501):
        coordinador.iniciar_ciclo(numero, "main")
        coordinador.registrar_ciclo_completado(numero, "main")
    assert estados_del_historial(coordinador) == ["STARTING", "RUNNING"]
    assert coordinador.obtener_estado_runtime()["cycle_count"] == 500


# --- Compatibilidad legacy y protección del singleton ------------------------

def test_interfaz_legacy_de_state_coordinator_se_conserva(coordinador):
    coordinador.update_state({
        "system_state_type": "ACTIVE",
        "system_state_reason": "PAPER local",
    })
    coordinador.update_state("market_data", "healthy", {"symbols": 2})
    estado = coordinador.get_state("current")
    assert estado["system_state_type"] == "ACTIVE"
    assert estado["system_state_reason"] == "PAPER local"
    assert coordinador.get_system_state().components["market_data"]["status"] == "healthy"


def test_mark_ready_legacy_no_fabrica_un_estado_sano(coordinador):
    coordinador.mark_ready()
    assert coordinador.is_healthy() is False
    assert coordinador.get_system_state().is_ready is False
    assert coordinador.obtener_estado_runtime()["state"] == "STOPPED"


def test_salud_legacy_se_deriva_del_ciclo_real(coordinador):
    coordinador.iniciar_arranque("arranque", "test")
    assert coordinador.get_system_state().health_status == "initializing"
    coordinador.iniciar_ciclo(1, "main")
    assert coordinador.is_healthy() is True
    coordinador.registrar_fallo(RuntimeError("x"), "main")
    assert coordinador.get_system_state().health_status == "unhealthy"


def test_reset_instance_se_rechaza_con_el_runtime_activo(coordinador):
    coordinador.iniciar_arranque("arranque", "test")
    assert StateCoordinator.reset_instance() is False
    assert StateCoordinator.get_instance() is coordinador
    assert StateCoordinator.reset_instance(forzar=True) is True
    assert StateCoordinator.get_instance() is not coordinador
