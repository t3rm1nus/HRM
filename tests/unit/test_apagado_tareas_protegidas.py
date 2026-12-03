"""Regresión: el apagado global cancelaba la tarea del servidor Uvicorn y main.py
terminaba con un traceback ``CancelledError`` en lugar de salir limpiamente.

Se usan tareas asyncio reales; no hay mocks.
"""
import asyncio

from system import shutdown_manager

ESPERA_INDEFINIDA_SEGUNDOS = 3600
CEDER_CONTROL_SEGUNDOS = 0


async def _esperar_indefinidamente() -> None:
    await asyncio.sleep(ESPERA_INDEFINIDA_SEGUNDOS)


async def _crear_tarea_en_espera() -> asyncio.Task:
    tarea = asyncio.create_task(_esperar_indefinidamente())
    await asyncio.sleep(CEDER_CONTROL_SEGUNDOS)
    return tarea


async def _cancelar_y_limpiar(tarea: asyncio.Task) -> None:
    tarea.cancel()
    await asyncio.gather(tarea, return_exceptions=True)


async def _ejecutar_cancelacion_con_una_tarea_protegida() -> tuple[asyncio.Task, asyncio.Task]:
    protegida = await _crear_tarea_en_espera()
    cancelable = await _crear_tarea_en_espera()
    shutdown_manager.registrar_tarea_protegida(protegida)

    await shutdown_manager._cancel_pending_tasks()

    return protegida, cancelable


def test_el_apagado_global_no_cancela_las_tareas_protegidas():
    async def escenario() -> bool:
        protegida, cancelable = await _ejecutar_cancelacion_con_una_tarea_protegida()
        sigue_viva = not protegida.done()
        await _cancelar_y_limpiar(protegida)
        return sigue_viva

    assert asyncio.run(escenario())


def test_el_apagado_global_sigue_cancelando_las_tareas_no_protegidas():
    async def escenario() -> bool:
        protegida, cancelable = await _ejecutar_cancelacion_con_una_tarea_protegida()
        fue_cancelada = cancelable.cancelled()
        await _cancelar_y_limpiar(protegida)
        return fue_cancelada

    assert asyncio.run(escenario())


def test_una_tarea_protegida_terminada_se_desregistra_sola():
    async def escenario() -> bool:
        tarea = asyncio.create_task(asyncio.sleep(CEDER_CONTROL_SEGUNDOS))
        shutdown_manager.registrar_tarea_protegida(tarea)
        await tarea
        await asyncio.sleep(CEDER_CONTROL_SEGUNDOS)
        return tarea not in shutdown_manager._tareas_protegidas

    assert asyncio.run(escenario())
