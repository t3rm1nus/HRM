"""Orquestación del ciclo de vida: arranque, fallos, apagado y bucle (Fase 2)."""
import asyncio
from types import SimpleNamespace

import pytest

import main
from api.servicios.servicio_estado_vivo import servicio_estado_vivo
from orquestacion import apagado, bucle_principal, coordinacion_estado
from orquestacion.modelos import EstadoEjecucion
from system.bloqueo_proceso_runtime import BloqueoProcesoRuntime
from system.state_coordinator import StateCoordinator


@pytest.fixture(autouse=True)
def entorno_aislado(monkeypatch, tmp_path):
    monkeypatch.setenv("HRM_LOCK_PATH", str(tmp_path / "hrm.lock"))
    monkeypatch.setattr(main, "determinar_modo_operacion", lambda: "simulated")
    monkeypatch.setattr(main, "preparar_perfil_sesion", lambda modo: None)
    monkeypatch.setattr(main, "crear_coordinador_estado", crear_coordinador)
    async def sin_shutdown(): return None
    async def sin_senales(): return None
    monkeypatch.setattr(apagado, "shutdown", sin_shutdown)
    monkeypatch.setattr(apagado, "stop_signal_verification", sin_senales)


def crear_coordinador(modo):
    coordinador = StateCoordinator(mode=modo)
    servicio_estado_vivo.registrar_coordinador(coordinador)
    return coordinador


def estados(coordinador):
    return [e["state"] for e in coordinador.obtener_estado_runtime()["history"]]


async def ejecutar_main_con(monkeypatch, preparar, bucle=None, evento=None):
    evento = evento or asyncio.Event()
    monkeypatch.setattr(main, "preparar_runtime", preparar)
    if bucle:
        monkeypatch.setattr(main, "ejecutar_bucle_principal", bucle)
    ejecucion = EstadoEjecucion()
    try:
        await main.ejecutar_runtime(evento, ejecucion)
    except Exception as error:
        main.registrar_fallo_fatal(error, ejecucion)
    finally:
        await main.apagar_runtime(ejecucion)
    return ejecucion


@pytest.mark.asyncio
async def test_arranque_y_parada_normal_publica_todo_y_libera_recursos(monkeypatch):
    runtime = SimpleNamespace(cartera=None)
    async def preparar(c, m): return runtime
    evento = asyncio.Event()
    async def bucle(rt, ev):
        servicio_estado_vivo.registrar_inicio_ciclo(1)
        servicio_estado_vivo.registrar_ciclo(1)
        ev.set()
    ejecucion = await ejecutar_main_con(monkeypatch, preparar, bucle, evento)
    assert estados(ejecucion.coordinador) == ["STARTING", "RUNNING", "STOPPING", "STOPPED"]
    assert ejecucion.servicios is None and ejecucion.bloqueo is None
    assert BloqueoProcesoRuntime().adquirir(), "el cerrojo de proceso quedó libre"


@pytest.mark.asyncio
async def test_error_durante_el_arranque_deja_error(monkeypatch):
    async def preparar(c, m): raise RuntimeError("falta claude.zip")
    ejecucion = await ejecutar_main_con(monkeypatch, preparar)
    estado = ejecucion.coordinador.obtener_estado_runtime()
    assert estado["state"] == "ERROR" and "claude.zip" in estado["last_error"]
    assert ejecucion.bloqueo is None and ejecucion.servicios is None


@pytest.mark.asyncio
async def test_sin_datos_de_mercado_es_error_y_no_parada_limpia(monkeypatch):
    async def preparar(c, m): return None
    ejecucion = await ejecutar_main_con(monkeypatch, preparar)
    estado = ejecucion.coordinador.obtener_estado_runtime()
    assert estado["state"] == "ERROR"
    assert "datos de mercado" in estado["last_error"]


@pytest.mark.asyncio
async def test_cierre_inesperado_del_bucle_se_refleja_como_error(monkeypatch):
    async def preparar(c, m): return SimpleNamespace(cartera=None)
    async def bucle(rt, ev):
        servicio_estado_vivo.registrar_inicio_ciclo(1)
        servicio_estado_vivo.registrar_ciclo(1)
    ejecucion = await ejecutar_main_con(monkeypatch, preparar, bucle)
    estado = ejecucion.coordinador.obtener_estado_runtime()
    assert estado["state"] == "ERROR" and "sin solicitud de parada" in estado["last_error"]


@pytest.mark.asyncio
async def test_segundo_arranque_en_el_mismo_proceso_se_rechaza_sin_tocar_el_primero(monkeypatch):
    entrada = asyncio.Event(); salir = asyncio.Event()
    async def preparar(c, m): return SimpleNamespace(cartera=None)
    async def bucle_largo(rt, ev):
        servicio_estado_vivo.registrar_inicio_ciclo(1)
        entrada.set(); await salir.wait(); ev.set()
    primera = asyncio.create_task(ejecutar_main_con(monkeypatch, preparar, bucle_largo))
    await entrada.wait()
    segunda = await ejecutar_main_con(monkeypatch, preparar, bucle_largo)
    assert segunda.arranque_rechazado and segunda.servicios is None
    coordinador = StateCoordinator.get_instance()
    assert coordinador.estado_runtime.value == "RUNNING"
    salir.set()
    primera_ejecucion = await primera
    assert primera_ejecucion.coordinador.estado_runtime.value == "STOPPED"


@pytest.mark.asyncio
async def test_rechazo_por_otro_proceso_no_arranca_nada(monkeypatch, tmp_path):
    ajeno = BloqueoProcesoRuntime(tmp_path / "hrm.lock"); assert ajeno.adquirir()
    llamado = []
    async def preparar(c, m): llamado.append(1)
    ejecucion = await ejecutar_main_con(monkeypatch, preparar)
    ajeno.liberar()
    assert ejecucion.arranque_rechazado and not llamado
    assert ejecucion.coordinador.estado_runtime.value == "STOPPED"


@pytest.mark.asyncio
async def test_cancelacion_cuenta_como_parada_pedida_no_como_fallo(monkeypatch):
    async def preparar(c, m): return SimpleNamespace(cartera=None)
    async def bucle(rt, ev):
        servicio_estado_vivo.registrar_inicio_ciclo(1)
        await asyncio.sleep(60)
    monkeypatch.setattr(main, "preparar_runtime", preparar)
    monkeypatch.setattr(main, "ejecutar_bucle_principal", bucle)
    tarea = asyncio.create_task(main.main(asyncio.Event()))
    monkeypatch.setattr(main, "aplicar_politica_modo_live", lambda: asyncio.sleep(0))
    await asyncio.sleep(0.2)
    tarea.cancel()
    with pytest.raises(asyncio.CancelledError):
        await tarea
    assert StateCoordinator.get_instance().estado_runtime.value == "STOPPED"


@pytest.mark.asyncio
async def test_fallo_al_detener_servicios_igualmente_libera_el_cerrojo(tmp_path):
    bloqueo = BloqueoProcesoRuntime(tmp_path / "x.lock"); bloqueo.adquirir()
    class Roto:
        controlador = SimpleNamespace(desconectar=lambda: (_ for _ in ()).throw(RuntimeError("x")))
        publicador = None
    ejecucion = EstadoEjecucion(servicios=Roto(), bloqueo=bloqueo)
    await apagado.liberar_servicios_y_bloqueo(ejecucion)
    assert ejecucion.bloqueo is None and not bloqueo.adquirido


# --- Bucle ---------------------------------------------------------------

@pytest.fixture
def bucle_rapido(monkeypatch):
    monkeypatch.setattr(bucle_principal, "SEGUNDOS_POR_CICLO", 0.0)
    monkeypatch.setattr(bucle_principal, "marcar_inicio_bucle", lambda rt: None)


@pytest.mark.asyncio
async def test_ciclo_sin_datos_no_deja_ciclo_abierto(bucle_rapido, monkeypatch):
    coordinador = crear_coordinador("simulated"); coordinador.iniciar_arranque("t", "t")
    evento = asyncio.Event()
    async def ciclo_sin_trabajo(rt, ciclo_id, acum):
        servicio_estado_vivo.registrar_inicio_ciclo(ciclo_id)
        if ciclo_id == 3: evento.set()
    monkeypatch.setattr(bucle_principal, "ejecutar_ciclo", ciclo_sin_trabajo)
    await bucle_principal.ejecutar_bucle_principal(SimpleNamespace(), evento)
    assert coordinador.obtener_estado_runtime()["cycle_in_progress"] is False


@pytest.mark.asyncio
async def test_bucle_no_ejecuta_ciclos_en_pausa_y_continua_al_reanudar(bucle_rapido, monkeypatch):
    coordinador = crear_coordinador("simulated"); coordinador.iniciar_arranque("t", "t")
    coordinador.iniciar_ciclo(1, "t"); coordinador.registrar_ciclo_completado(1, "t")
    coordinador.pausar("x", "t")
    ejecutados = []
    evento = asyncio.Event()
    async def ciclo(rt, ciclo_id, acum):
        servicio_estado_vivo.registrar_inicio_ciclo(ciclo_id)
        ejecutados.append(ciclo_id); evento.set()
    monkeypatch.setattr(bucle_principal, "ejecutar_ciclo", ciclo)
    tarea = asyncio.create_task(bucle_principal.ejecutar_bucle_principal(SimpleNamespace(), evento))
    await asyncio.sleep(0.1)
    assert ejecutados == [] and not tarea.done()
    coordinador.reanudar("ok", "t")
    await asyncio.wait_for(tarea, 2)
    assert ejecutados == [1] and coordinador.estado_runtime.value == "RUNNING"


@pytest.mark.asyncio
async def test_parada_durante_pausa_termina_el_bucle(bucle_rapido, monkeypatch):
    coordinador = crear_coordinador("simulated"); coordinador.iniciar_arranque("t", "t")
    coordinador.iniciar_ciclo(1, "t"); coordinador.registrar_ciclo_completado(1, "t")
    coordinador.pausar("x", "t")
    tarea = asyncio.create_task(bucle_principal.ejecutar_bucle_principal(SimpleNamespace(), asyncio.Event()))
    await asyncio.sleep(0.05)
    coordinador.iniciar_parada("fin", "t")
    await asyncio.wait_for(tarea, 2)


@pytest.mark.asyncio
async def test_error_irrecuperable_publica_error_fatal(bucle_rapido, monkeypatch):
    from orquestacion import recuperacion_ciclo
    from system.error_recovery_manager import RecoveryActionType
    coordinador = crear_coordinador("simulated"); coordinador.iniciar_arranque("t", "t")
    class Rec:
        async def handle_cycle_error(self, **k):
            return SimpleNamespace(action=RecoveryActionType.SHUTDOWN, wait_seconds=0, recovery_steps_taken=[])
    async def ciclo_roto(rt, ciclo_id, acum):
        servicio_estado_vivo.registrar_inicio_ciclo(ciclo_id); raise ValueError("irrecuperable")
    monkeypatch.setattr(bucle_principal, "ejecutar_ciclo", ciclo_roto)
    await bucle_principal.ejecutar_bucle_principal(SimpleNamespace(recuperacion_errores=Rec(), estado={}), asyncio.Event())
    estado = coordinador.obtener_estado_runtime()
    assert estado["state"] == "ERROR" and estado["recoverable"] is False
