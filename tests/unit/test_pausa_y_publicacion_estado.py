"""Pausa/reanudación, publicador de estado, controlador por bus (Fase 2)."""
import asyncio
import threading

import pytest

from comms.message_bus import Message, MessageBus
from system.controlador_ciclo_vida import ControladorCicloVida
from system.estados_runtime import TOPICO_COMANDO, TOPICO_ESTADO
from system.publicador_estado_runtime import PublicadorEstadoRuntime
from system.state_coordinator import StateCoordinator


@pytest.fixture
def coordinador():
    return StateCoordinator(mode="simulated")


def arrancar_en_running(coordinador):
    coordinador.iniciar_arranque("t", "t")
    coordinador.iniciar_ciclo(1, "t")
    coordinador.registrar_ciclo_completado(1, "t")


def test_pausa_solo_desde_running(coordinador):
    assert coordinador.pausar("x", "t") is False
    arrancar_en_running(coordinador)
    assert coordinador.pausar("x", "t") is True
    assert coordinador.obtener_estado_runtime()["state"] == "PAUSED"
    assert coordinador.esta_pausado()


def test_reanudar_no_publica_running_hasta_que_empiece_un_ciclo(coordinador):
    arrancar_en_running(coordinador)
    coordinador.pausar("x", "t")
    assert coordinador.reanudar("listo", "operador") is True
    assert coordinador.obtener_estado_runtime()["state"] == "PAUSED"
    assert not coordinador.esta_pausado()
    coordinador.iniciar_ciclo(2, "t")
    estado = coordinador.obtener_estado_runtime()
    assert estado["state"] == "RUNNING"
    assert estado["component"] == "operador"


def test_no_se_abre_ciclo_en_pausa(coordinador):
    arrancar_en_running(coordinador)
    coordinador.pausar("x", "t")
    with pytest.raises(RuntimeError):
        coordinador.iniciar_ciclo(2, "t")


def test_pausar_cancela_una_reanudacion_pendiente(coordinador):
    arrancar_en_running(coordinador)
    coordinador.pausar("x", "t")
    coordinador.reanudar("y", "t")
    assert coordinador.pausar("otra", "t") is True
    assert coordinador.esta_pausado()


def test_observador_defectuoso_no_rompe_la_transicion(coordinador):
    def roto(evento):
        raise ValueError("boom")
    coordinador.suscribir_cambios_estado(roto)
    assert coordinador.iniciar_arranque("t", "t") is True
    assert coordinador.estado_runtime.value == "STARTING"


def test_observador_recibe_eventos_en_orden_sin_el_lock(coordinador):
    vistos = []
    coordinador.suscribir_cambios_estado(
        lambda e: vistos.append((e.secuencia, coordinador.obtener_estado_runtime()["state"])))
    arrancar_en_running(coordinador)
    assert [s for s, _ in vistos] == [1, 2]


@pytest.mark.asyncio
async def test_publicador_emite_en_bus_y_websocket_y_no_deja_tareas(coordinador):
    bus = MessageBus()
    recibidos, ws = [], []

    async def handler(mensaje):
        recibidos.append(mensaje.payload["state"])

    async def emitir(estado):
        ws.append(estado["runtime_state"])

    await bus.subscribe(TOPICO_ESTADO, handler)
    publicador = PublicadorEstadoRuntime(bus, emitir, lambda: coordinador.obtener_estado_runtime() | {"runtime_state": coordinador.estado_runtime.value})
    publicador.iniciar(coordinador)
    arrancar_en_running(coordinador)
    coordinador.iniciar_parada("fin", "t")
    coordinador.finalizar_parada()
    await publicador.detener()
    assert recibidos == ["STARTING", "RUNNING", "STOPPING", "STOPPED"]
    assert len(ws) == 4
    assert not publicador.activo
    assert bus.handlers_pendientes == 0


@pytest.mark.asyncio
async def test_publicador_acepta_eventos_desde_otro_hilo(coordinador):
    bus = MessageBus()
    recibidos = []

    async def handler(m):
        recibidos.append(m.payload["state"])

    async def emitir(_):
        return None

    await bus.subscribe(TOPICO_ESTADO, handler)
    publicador = PublicadorEstadoRuntime(bus, emitir, lambda: {})
    publicador.iniciar(coordinador)
    hilo = threading.Thread(target=lambda: coordinador.iniciar_arranque("t", "hilo"))
    hilo.start(); hilo.join()
    await publicador.detener()
    assert recibidos == ["STARTING"]


@pytest.mark.asyncio
async def test_fallo_del_websocket_no_detiene_la_publicacion(coordinador):
    bus = MessageBus()
    llamadas = []

    async def emitir(_):
        llamadas.append(1)
        raise ConnectionError("cliente caído")

    publicador = PublicadorEstadoRuntime(bus, emitir, lambda: {})
    publicador.iniciar(coordinador)
    arrancar_en_running(coordinador)
    await publicador.detener()
    assert len(llamadas) == 2


@pytest.mark.asyncio
async def test_comandos_por_bus_pausan_reanudan_y_detienen(coordinador):
    bus = MessageBus()
    evento = asyncio.Event()
    controlador = ControladorCicloVida(coordinador, bus, evento.set)
    await controlador.conectar()
    arrancar_en_running(coordinador)

    await bus.publish(Message(TOPICO_COMANDO, {"comando": "pausar", "componente": "l2"}))
    await bus.esperar_pendientes()
    assert coordinador.estado_runtime.value == "PAUSED"

    await bus.publish(Message(TOPICO_COMANDO, {"comando": "reanudar"}))
    await bus.esperar_pendientes()
    assert not coordinador.esta_pausado()

    await bus.publish(Message(TOPICO_COMANDO, {"comando": "detener", "motivo": "orden"}))
    await bus.esperar_pendientes()
    assert coordinador.estado_runtime.value == "STOPPING"
    assert evento.is_set()
    await controlador.desconectar()


@pytest.mark.asyncio
async def test_comando_desconocido_o_invalido_se_ignora(coordinador):
    bus = MessageBus()
    controlador = ControladorCicloVida(coordinador, bus, lambda: None)
    await controlador.conectar()
    arrancar_en_running(coordinador)
    for payload in ({"comando": "arrancar_live"}, {}, {"comando": None}):
        await bus.publish(Message(TOPICO_COMANDO, payload))
    await bus.esperar_pendientes()
    assert coordinador.estado_runtime.value == "RUNNING"


@pytest.mark.asyncio
async def test_publicador_tolera_que_el_apagado_global_cancele_su_tarea(coordinador):
    async def emitir(_):
        return None

    publicador = PublicadorEstadoRuntime(MessageBus(), emitir, lambda: {})
    publicador.iniciar(coordinador)
    publicador._tarea.cancel()
    await asyncio.sleep(0)
    await publicador.detener()
    assert not publicador.activo


@pytest.mark.asyncio
async def test_la_tarea_del_publicador_se_registra_como_protegida(coordinador):
    protegidas = []

    async def emitir(_):
        return None

    publicador = PublicadorEstadoRuntime(MessageBus(), emitir, lambda: {}, proteger_tarea=protegidas.append)
    publicador.iniciar(coordinador)
    assert protegidas == [publicador._tarea]
    await publicador.detener()
