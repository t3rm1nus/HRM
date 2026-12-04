# INFORME FASE 2 — Estado global y coordinación del runtime

Fecha de validación: 2026-12-04. Python 3.12.3, Node 22.
Alcance: sin cambios en estrategias, señales, reglas de riesgo ni ejecución PAPER. LIVE sigue deshabilitado (no se añadió ningún comando de arranque ni de modo LIVE).

## 1. Inspección y decisión de fuente de verdad

| Componente | Papel | Decisión |
|---|---|---|
| `system/state_coordinator.py` | Singleton con estado compartido y ciclo de vida parcial (`STOPPED…FAILED`, con `DEGRADED`) | **Fuente única de verdad.** Se conserva y se le delega la lógica de ciclo de vida |
| `core/state_manager.py` | Ya delega en `StateCoordinator`; su `system_state_type` (ACTIVE/BLIND) es otro concepto (confianza en la cartera) | Sin cambios |
| `api/servicios/servicio_estado_vivo.py` | Fachada de la API sobre el coordinador | Adaptada |
| `comms/message_bus.py` | Bus asyncio en memoria | Reutilizado; se le añade seguimiento de tareas |
| `application/runner_module.py`, `system/runtime_loop.py` | Código heredado, no usado por `main.py` (`runner_module` referencia `get_config` sin definir) | No se tocan; se documentan como deuda |

No se creó un segundo gestor de estado: la lógica se extrajo del coordinador a una máquina de estados (responsabilidad única) y el coordinador la expone.

## 2. Hallazgos (defectos previos)

1. **Contrato API↔frontend roto:** el esquema zod solo admitía `running|paused`, pero el backend publicaba `starting/degraded/stopping/failed`; además `STOPPED` se mostraba como `paused`.
2. Un ciclo sin datos o con early-return dejaba `cycle_in_progress=True` indefinidamente.
3. Sin datos de mercado el arranque terminaba como parada limpia, no como fallo.
4. Un error irrecuperable del ciclo (acción `SHUTDOWN`) no se reflejaba en el estado.
5. El historial (200 eventos) se llenaba con «Ciclo N completado» y expulsaba las transiciones reales.
6. `memory_reset()` (cleanup) podía reiniciar el singleton con el runtime vivo, creando una segunda fuente de verdad en `STOPPED`.
7. `mark_ready()` publicaba «healthy» sin ciclo real.
8. Nada impedía dos procesos `python main.py`: el segundo fallaba al enlazar el puerto pero su runtime podía operar sobre la misma cartera.
9. `MessageBus` lanzaba handlers con `create_task` sin referencia (tareas imposibles de esperar al apagar).
10. Hallado en la prueba real: `shutdown()` cancela todas las tareas pendientes, incluido el nuevo publicador → traceback al apagar (corregido con `registrar_tarea_protegida`).

## 3. Diseño implementado

**Estados** (`system/estados_runtime.py`): `STOPPED, STARTING, RUNNING, PAUSED, STOPPING, ERROR`.

```
STOPPED  -> STARTING | ERROR (fallo previo a adquirir)
STARTING -> RUNNING | STOPPING | ERROR
RUNNING  -> PAUSED | STOPPING | ERROR
PAUSED   -> RUNNING | STOPPING | ERROR
STOPPING -> STOPPED | ERROR
ERROR    -> STARTING | RUNNING (solo recuperable) | STOPPING
```

- `DEGRADED` y `FAILED` desaparecen: un fallo de ciclo recuperable es `ERROR` con `recoverable=true`; un fallo fatal es `ERROR` con `recoverable=false` y **permanece visible** tras el apagado.
- **RUNNING solo se publica al comenzar un ciclo real.** Tras un error recuperable solo vuelve a RUNNING cuando un ciclo se **completa** con éxito. Tras una pausa, la reanudación se hace efectiva al empezar el siguiente ciclo.
- `trading_active` exige además RUNNING con ciclo en curso o completado hace ≤30 s. Un WebSocket conectado o la existencia del proceso no cambian el estado.

**Módulos nuevos**

| Archivo | Responsabilidad |
|---|---|
| `system/estados_runtime.py` | Estados, transiciones, excepciones, evento inmutable |
| `system/maquina_estados_runtime.py` | Transiciones atómicas, un solo runtime y un solo ciclo abierto, historial |
| `system/difusor_cambios_estado.py` | Entrega ordenada a observadores fuera del lock |
| `system/publicador_estado_runtime.py` | Publica cada transición en `MessageBus` (`runtime.estado`) y WebSocket; cola única, drenada al apagar |
| `system/controlador_ciclo_vida.py` | Comandos por bus (`runtime.comando`): `pausar`, `reanudar`, `detener` |
| `system/bloqueo_proceso_runtime.py` | Cerrojo del SO entre procesos (`flock`/`msvcrt`); lo libera el SO si el proceso muere |
| `orquestacion/servicios_ciclo_vida.py` | Ensamblado y parada de los servicios anteriores |

**Registro de cambios:** cada transición guarda `sequence, state, previous_state, timestamp (UTC), reason, component`. El historial solo contiene transiciones.

**Parada ordenada** (`orquestacion/apagado.py`): detecta cierre inesperado (→ ERROR), `STOPPING` → shutdown global → `STOPPED`, y en `finally` detiene publicador/controlador (esperando handlers del bus) y libera el cerrojo aunque falle un paso.

**API:** `/status` devuelve `status` = estado en minúsculas, `runtime_state`, `reason`, `component`, `updated_at`, `last_error` y nuevo `recoverable`. La consulta es solo lectura (probado: no cambia `sequence` ni historial).

**Frontend:** esquema zod y tipos ampliados a los seis estados.

## 4. Validación

| Validación | Resultado |
|---|---|
| `pytest` completo | **483 passed** (baseline 429; +54 pruebas) |
| Frontend `typecheck` / `npm test` / `lint` | OK / 171 passed / OK |
| `python main.py` real (sin `claude.zip`) | `STOPPED→STARTING` (visible por `/status`) → `ERROR` con motivo; salida 0; cerrojo libre |
| Segundo `python main.py` simultáneo | Rechazado antes de preparar sesión ni runtime; el primero no se ve afectado |

Cobertura de los casos pedidos: arranque, parada, reinicio (tras parada y tras fallo), error durante arranque, error durante ciclo (recuperable e irrecuperable), doble arranque (secuencial, 16 hilos y entre procesos), parada durante una operación (el ciclo sigue abierto hasta terminar; no se abren más), consulta desde la API real (cliente ASGI sobre `api.app`), pausa/reanudación, publicador, comandos por bus, tareas sin colgar.

## 5. Criterios de aceptación

| Criterio | Estado |
|---|---|
| API y runtime muestran el mismo estado | Cumplido (prueba en los 6 estados) |
| No se pueden arrancar dos instancias | Cumplido (hilos, mismo proceso y procesos distintos) |
| Un fallo se refleja en el estado | Cumplido (arranque, ciclo, sin datos, cierre inesperado) |
| El apagado no deja tareas colgadas | Cumplido para publicador, controlador y handlers del bus; ver 6.2 |
| Consulta sin alterar el bot | Cumplido |

## 6. Limitaciones conocidas

1. **Entorno de pruebas:** el sandbox no tiene `torch` ni `transformers` utilizables. La suite se ejecutó con stubs **fuera del repositorio**; el runtime completo con modelos reales no se ha validado aquí (tampoco la carga de `claude.zip`, ver Fase 1 §3.1).
2. **Traceback de `CancelledError` de Uvicorn al apagar:** `shutdown_manager._cancel_pending_tasks` cancela la tarea interna de *lifespan* de Starlette, que escribe un traceback. Ya existía (era la mención sin analizar de Fase 1); no afecta al código de salida. No se modifica para no ampliar el alcance.
3. Los handlers de bus lanzados justo antes de `shutdown()` pueden ser cancelados por este (son breves). El estado de la API no depende de ellos.
4. El cerrojo de proceso en **Windows** (`msvcrt.locking`) está implementado pero **no probado**; en Linux sí (incluido proceso hijo y muerte del propietario).
5. El segundo proceso sigue intentando enlazar el puerto y sale con código 3 (comportamiento previo de Uvicorn); ahora, además, no arranca runtime.
6. **No hay endpoints HTTP de control** (pausa/reanudación/parada): solo por código o bus. Es decisión deliberada para no abrir superficie de control en esta fase.
7. Los `.bat`/`hrm_control.ps1` operan a nivel de proceso; no se han revisado.
8. Un error de ciclo durante `PAUSED` solo se anota en `last_error` (la pausa prevalece).
9. `RUNNING` sin ciclo reciente (>30 s) mantiene `runtime_state=RUNNING` con `trading_active=false`; no hay un watchdog que lo convierta en ERROR.

## 7. Cambios de contrato a tener en cuenta

- Estados `FAILED`→`ERROR` y eliminación de `DEGRADED`.
- `StateCoordinator.reset_instance()` devuelve `bool` y se rechaza con el runtime activo (usar `forzar=True` en pruebas; `tests/conftest.py` ya lo hace).
- `adquirir_runtime(coordinador, ejecucion)` recibe ahora la ejecución.
- `mark_ready()` es un no-op con aviso.
