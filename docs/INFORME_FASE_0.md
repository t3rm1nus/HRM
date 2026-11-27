# INFORME_FASE_0.md
# HRM — Congelación y auditoría de la versión de partida

**Fecha de auditoría:** 27-11-2026  
**Repositorio:** https://github.com/t3rm1nus/HRM  
**Rama:** `master`  
**Commit auditado:** `c7a2b49fa29bc0fe2ff79f4b83c641a6a87711b4`  
**Commit anterior:** `3ae9052df104eee66ad14b43a913bfdb1dbc1016`  
**Mensaje del commit auditado:** `main cambiado por claude`  
**Ámbito:** auditoría estática de solo lectura del árbol y de los archivos fuente accesibles en GitHub.

> Este informe no modifica el repositorio. No se han ejecutado el bot, los tests, el backend ni el frontend. Por tanto, distingue entre implementación encontrada, conexión visible en el código y comportamiento probado. No se declara funcional ningún componente únicamente por existir su implementación.

---

## 1. Resumen ejecutivo

HRM ha evolucionado desde el `main.py` monolítico hacia una orquestación distribuida en módulos. El `main.py` actual utiliza principalmente `orquestacion/`, `system/state_coordinator.py`, `storage/perfil_datos.py` y `api/`. La ejecución actual construye un `TradingPipelineManager` con un `ExecutionGateway` inyectado y ejecuta el ciclo desde `orquestacion/bucle_principal.py` y `orquestacion/ciclo_trading.py`.

Se encuentra implementada la separación PAPER `persistente` / `limpia`, con selección de perfil, rutas diferenciadas, migración de datos legacy y limpieza acotada al perfil seleccionado. El modo de sesión predeterminado es PERSISTENTE. `.env.example` declara `PAPER_MODE=true`, `BINANCE_MODE=paper` y `HRM_ENABLE_LIVE_TRADING=false`.

La API `/status` consulta el `StateCoordinator` a través de `ServicioEstadoVivo`. El ciclo de trading notifica eventos WebSocket al completar cada ciclo. Hay pruebas específicas de ciclo de vida, perfiles y cliente simulado, pero no se han ejecutado en esta auditoría.

**Conclusión:** la arquitectura tiene una base apreciable y varios elementos de la Fase 2 ya están implementados. Sin embargo, no se puede certificar todavía la estabilidad integral de PAPER, el aislamiento de datos, la seguridad de los caminos de arranque ni la sincronización de estado. Hay defectos potencialmente bloqueantes que deben validarse antes de iniciar la Fase 1 o modificar lógica.

### Estado de aceptación de Fase 0

| Criterio | Resultado |
|---|---|
| Identificar versión y estructura | Hecho |
| Identificar punto de entrada actual | Hecho |
| Inventariar L1, L2 y L3 | Hecho a nivel de estructura; integración dinámica pendiente |
| Revisar perfiles PAPER | Implementación revisada; datos locales no verificables |
| Identificar gestores/clientes/estado duplicados | Hecho |
| Identificar componentes conectados y desconectados | Conexiones estáticas trazadas; ejecución real pendiente |
| Confirmar PAPER predeterminado | Confirmado en configuración versionada |
| Ejecutar pruebas | No ejecutado |
| Comprobar datos/configuración local | No verificable desde GitHub |
| No modificar comportamiento ni datos | Cumplido: auditoría de solo lectura |

---

## 2. Identificación de la versión

- Repositorio público: `t3rm1nus/HRM`.
- Rama predeterminada: `master`.
- HEAD: `c7a2b49fa29bc0fe2ff79f4b83c641a6a87711b4`.
- Árbol Git: `c818ddb4ac06878b8c3ed11ef5f3d9bbd27f7756`.
- Entradas del árbol recursivo: 762.
- Commit anterior: `3ae9052df104eee66ad14b43a913bfdb1dbc1016`.
- El último commit visible fue realizado el 27-11-2026 a las 22:49:23 UTC.

La auditoría se refiere exactamente a ese SHA. Si `master` avanza, debe repetirse la identificación antes de aplicar cualquier cambio.

---

## 3. Estructura arquitectónica

Directorios principales identificados:

- `api/`: aplicación FastAPI, esquemas, rutas y servicios.
- `app/`: módulos auxiliares de arranque/runtime presentes en el repositorio.
- `application/`: existe `runner_module.py`; su papel respecto al punto de entrada actual debe mantenerse documentado como alternativo/pendiente de trazado.
- `backtesting/`: scripts y herramientas de backtesting.
- `comms/`: configuración y MessageBus.
- `core/`: configuración, cartera, estado legacy, validación, métricas y utilidades.
- `l1_operational/`: datos operativos, órdenes, validadores, exchange simulado y gateway.
- `l2_tactic/`: señales tácticas, indicadores, controles de riesgo e integraciones ML/RL.
- `l3_strategy/`: régimen, filtros, agregación y decisión estratégica.
- `orquestacion/`: arranque, ensamblado, ciclo, recuperación, sincronización y apagado.
- `sentiment/`: gestión de sentimiento.
- `storage/`: persistencia y perfiles PAPER.
- `system/`: bootstrap, coordinador de estado, runtime/cleanup y pipeline legacy/compartido.
- `tests/`: pruebas Python.
- `frontend/`: aplicación React/TypeScript, tests, configuración y lockfile npm.

También hay documentación, scripts de diagnóstico, archivos `.bak` y otros artefactos históricos. No se propone borrar ni mover ninguno durante esta fase.

---

## 4. Punto de entrada y flujo real de arranque

### 4.1 Punto de entrada activo

`main.py` es el punto de entrada actual identificado. Importa y ejecuta:

- `orquestacion.seguridad_modo.aplicar_politica_modo_live`
- `orquestacion.seguridad_modo.determinar_modo_operacion`
- `orquestacion.coordinacion_estado.preparar_perfil_sesion`
- `orquestacion.coordinacion_estado.crear_coordinador_estado`
- `orquestacion.coordinacion_estado.adquirir_runtime`
- `orquestacion.arranque.preparar_runtime`
- `orquestacion.bucle_principal.ejecutar_bucle_principal`
- `orquestacion.apagado.apagar_runtime`

También integra FastAPI/Uvicorn en el mismo proceso mediante `ejecutar_runtime_con_api()`.

### 4.2 Flujo observado

1. `main.py` aplica la política de modo.
2. Determina PAPER o LIVE.
3. Prepara el perfil de datos mediante `preparar_sesion()`.
4. Crea e inyecta el `StateCoordinator`.
5. Adquiere el runtime de forma atómica.
6. Ensambla los componentes.
7. Carga datos de mercado iniciales.
8. Despliega posiciones iniciales.
9. Integra autoaprendizaje.
10. Aplica la regla fundamental.
11. Verifica que el mercado esté listo.
12. Guarda snapshot inicial de cartera.
13. Entra en `ejecutar_bucle_principal()`.
14. Cada ciclo se procesa desde `orquestacion/ciclo_trading.py`.
15. Al finalizar se actualizan registros y se notifica a la API/WebSocket.
16. En `finally`, se ejecuta el apagado global.

### 4.3 Bootstrap de compatibilidad

`system/bootstrap.py` contiene `SystemBootstrap`, pero su `initialize_system()` construye un contexto con `components` vacío. `orquestacion/componentes_base.py` captura excepciones de ese bootstrap y devuelve `{}`, tras lo cual la orquestación crea manualmente cartera, gestor de órdenes y L2.

Por tanto, el bootstrap de compatibilidad existe, pero no es la fuente efectiva de todos los componentes operativos. La creación manual en `orquestacion/componentes_base.py` es la ruta relevante que debe auditarse.

---

## 5. Perfiles PAPER: PERSISTENTE y LIMPIA

### 5.1 Archivos relevantes

- `storage/perfil_datos.py`
- `system/preparar_sesion.py`
- `api/servicios/servicio_modo_sesion.py`
- `api/esquemas/modo_sesion.py`
- `tests/unit/test_perfil_datos.py`
- `tests/unit/test_preparar_sesion.py`
- `frontend/src/api/modoSesion.ts`
- `frontend/src/hooks/useModoSesion.ts`
- `frontend/src/componentes/ControlModoSesion.tsx`
- `frontend/src/componentes/ui/SwitchModoSesion.tsx`

### 5.2 Comportamiento implementado

`storage/perfil_datos.py` define:

- `PERFIL_PERSISTENTE = "persistente"`
- `PERFIL_LIMPIO = "limpia"`
- `_PERFIL_ACTIVO = PERFIL_PERSISTENTE`

Rutas PAPER previstas:

```text
data/paper/persistente/
data/paper/limpia/
```

La ruta LIVE de cartera se separa:

```text
persistent_state/portfolio_state_live.json
```

El servicio `api/servicios/servicio_modo_sesion.py` establece `ModoSesion.PERSISTENTE` como valor predeterminado y guarda el modo configurado en:

```text
persistent_state/modo_sesion.json
```

`system/preparar_sesion.py`:

- Lee el modo de sesión.
- Evita aplicar el perfil LIMPIA cuando `es_modo_live=True`.
- En PAPER ejecuta la migración legacy a PERSISTENTE.
- Selecciona el directorio correspondiente.
- Limpia únicamente el perfil LIMPIA cuando se selecciona.
- Permite un reinicio PERSISTENTE diferido mediante marcador.
- En LIVE evita limpieza y migración PAPER.

### 5.3 Migración legacy

La migración se implementa en `storage/perfil_datos.py` mediante `migrar_datos_legacy_a_persistente()`.

Se observa:

- Marcador `persistent_state/migracion_paper_perfiles_v1.json`.
- Copia de cartera legacy solo cuando el JSON identifica modo `simulated` o `paper`.
- Copia de operaciones y log de cartera.
- Uso de archivo temporal y sustitución atómica en las funciones de copia.
- No sobrescribir destinos ya existentes durante reintentos parciales.
- El marcador se escribe al final del proceso.

La implementación parece diseñada para no borrar el origen durante la migración. No obstante, la seguridad de una instalación concreta requiere revisar los ficheros locales y comparar hashes/tamaños antes y después. No se ha hecho esa comprobación.

### 5.4 Limitación crítica de esta auditoría

El árbol Git consultado no contiene el contenido de los directorios operativos `data/paper/` ni el estado de usuario local. Por tanto, no es posible afirmar que los balances, historiales, logs o configuraciones de tu instalación estén intactos.

**No ejecutar ahora** el modo LIMPIA, el endpoint de reinicio de datos, scripts de limpieza ni migraciones manuales como método de diagnóstico.

---

## 6. Arquitectura L1, L2 y L3

### L1 — Operativa y ejecución

Archivos principales:

- `l1_operational/data_feed.py`
- `l1_operational/binance_client.py`
- `l1_operational/order_manager.py`
- `l1_operational/order_validators.py`
- `l1_operational/order_executors.py`
- `l1_operational/execution_gateway.py`
- `l1_operational/risk_guard.py`
- `l1_operational/simulated_exchange_client.py`
- `l1_operational/portfolio.py`
- `l1_operational/position_manager.py`
- `l1_operational/order_intent_builder.py`

La orquestación construye `OrderManager` con el cliente simulado y crea `ExecutionGateway` desde `orquestacion/pipeline.py`.

**Conexión estática:** el gateway se inyecta en `TradingPipelineManager` mediante `execution_gateway=...`. En `system/trading_pipeline_manager.py`, la ejecución delega en `self.execution_gateway.execute_orders(...)`; si falta, las órdenes se marcan rechazadas en lugar de recurrir al gestor directamente.

**No probado:** compra/venta completa, comisiones, slippage, balances, sincronización con cartera y persistencia tras reinicio.

### L2 — Táctica

Archivos representativos:

- `l2_tactic/tactical_signal_processor.py`
- `l2_tactic/main_processor.py`
- `l2_tactic/procesar_l2.py`
- `l2_tactic/signal_generator_refactored.py`
- `l2_tactic/signal_validator.py`
- `l2_tactic/position_sizer.py`
- `l2_tactic/risk_overlay.py`
- `l2_tactic/risk_controls/`
- `l2_tactic/indicators/`
- `l2_tactic/ensemble/`
- `l2_tactic/finrl_*`

La ruta de ensamblado solicita el procesador L2 desde `orquestacion/componentes_base.py` y lo pasa al pipeline. La influencia efectiva de cada generador/modelo debe comprobarse siguiendo el contrato de señales en una ejecución instrumentada.

### L3 — Estratégica

Archivos representativos:

- `l3_strategy/decision_maker.py`
- `l3_strategy/regime_classifier.py`
- `l3_strategy/l3_processor.py`
- `l3_strategy/l3_aggregator.py`
- `l3_strategy/l3_inference_pipeline.py`
- `l3_strategy/risk_manager.py`
- `l3_strategy/filters.py`
- `l3_strategy/regime_features.py`
- `l3_strategy/regime_specific_models.py`
- `l3_strategy/sentiment_inference.py`

La carpeta existe y contiene una arquitectura estratégica. La conexión completa de L3 con el ciclo activo no se certifica por inventario: debe verificarse qué salida estratégica consume L2 y qué resultado termina en una orden.

---

## 7. Gestores, exchanges y duplicidades

### 7.1 Clientes de exchange simulado

Se han encontrado dos clases diferentes:

- `l1_operational/simulated_exchange_client.py`
- `core/simulated_exchange_client.py`

No son intercambiables. Tienen contratos, inicialización, estado interno y métodos distintos.

La ruta activa visible en `system/bootstrap.py` importa el cliente de `l1_operational.simulated_exchange_client`.

**Riesgo:** imports accidentales de la clase `core` en componentes operativos podrían crear un segundo estado simulado independiente.

### 7.2 Gestores de órdenes

- `l1_operational/order_manager.py` es el gestor usado por `orquestacion/componentes_base.py`.
- `system/shutdown_manager.py` conserva una clase `HRMBootstrap` histórica/alternativa que también crea gestores y gateway.
- `system/runtime_loop.py` mantiene otra ruta de runtime con dependencias de `core.state_manager`, `DataFeed` y `MessageBus`.

No se deben mezclar esas rutas sin una decisión arquitectónica explícita.

### 7.3 Coordinación de estado

- `system/state_coordinator.py`: coordinador de ciclo de vida.
- `core/state_manager.py`: estado global legacy/compatibilidad.
- `api/servicios/servicio_estado_vivo.py`: fachada de lectura y publicación.
- `orquestacion/coordinacion_estado.py`: inyección del coordinador al arranque.

La ruta activa conecta `main.py` con `system.state_coordinator` a través de `orquestacion/coordinacion_estado.py`. Sin embargo, otros módulos antiguos siguen usando `core.state_manager`. Es una duplicidad que debe mantenerse aislada y documentada hasta que se determine si está realmente fuera de uso.

### 7.4 MessageBus

`comms/message_bus.py` implementa un bus asíncrono propio. `system/runtime_loop.py` importa y crea un `MessageBus`, pero el ciclo activo de `main.py` se ejecuta a través de `orquestacion/` y no se ha demostrado que dependa de ese bus.

No se declara el bus desconectado en todo el proyecto: se clasifica como integración pendiente de trazado en el camino activo.

---

## 8. ExecutionGateway y ruta de órdenes

Archivos:

- `orquestacion/pipeline.py`
- `l1_operational/execution_gateway.py`
- `l1_operational/order_manager.py`
- `system/trading_pipeline_manager.py`

La ruta actual de ensamblado crea:

```text
OrderManager
    ↓
ExecutionGateway
    ↓
TradingPipelineManager
```

El `TradingPipelineManager` recibe el gateway y delega en `execute_orders`. El método inspeccionado contiene un rechazo explícito si el gateway no está inicializado; no se observa fallback de ejecución directa desde ese método.

**Resultado estático:** la conexión que en auditorías anteriores aparecía pendiente está presente en este commit.

**Pendiente:** ejecutar una prueba de integración que demuestre que una orden válida atraviesa validación, riesgo, gateway, exchange simulado, actualización de cartera y persistencia. La presencia del gateway no certifica el circuito completo.

---

## 9. Estado global, ciclo de vida y API

### 9.1 Estados implementados

`system/state_coordinator.py` define:

- `STOPPED`
- `STARTING`
- `RUNNING`
- `DEGRADED`
- `STOPPING`
- `FAILED`

También define transiciones permitidas, bloqueo, timestamps, contador de ciclos, errores y motivo/componente del cambio.

La lista no coincide literalmente con la propuesta inicial de Fase 2 (`PAUSED`/`ERROR`): el proyecto utiliza `DEGRADED`/`FAILED`. No conviene renombrar estados sin revisar los contratos API y frontend.

### 9.2 API

`api/app.py` expone `/status`, `/health`, `/portfolio`, `/version` y `/ws`.

`/status` consulta `servicio_estado_vivo.obtener_estado_sistema()`, que lee el estado del `StateCoordinator`.

La fachada traduce los estados internos al vocabulario público. El estado público `paused` se utiliza cuando el runtime está detenido o cuando no se considera activo.

### 9.3 WebSockets

`api/servicios/servicio_websockets.py` implementa conexión, desconexión y difusión.

`api/servicios/servicio_estado_vivo.py` publica eventos de estado y resumen de cartera desde `notificar_ciclo()`. `orquestacion/ciclo_trading.py` invoca esa notificación al final del ciclo.

Por tanto, hay productor real en la ruta activa para eventos de ciclo/estado y cartera. No se ha demostrado que todos los tipos de evento (señales, operaciones, errores, heartbeat) tengan productores activos.

### 9.4 Validación pendiente

- Arranque real y transición STARTING → RUNNING.
- Ciclos sin datos y ciclos con errores.
- Estado stale tras más de 30 segundos sin ciclo.
- Parada durante ciclo.
- Fallo en bootstrap.
- Dos solicitudes concurrentes de arranque.
- Cierre Uvicorn y runtime.
- WebSocket con varios clientes y cliente desconectado.

---

## 10. Riesgos/bloqueantes detectados en lectura estática

### B0 — No se puede verificar el estado de datos local

No hay acceso al contenido de los ficheros de usuario no versionados. No se certifican balances, historiales ni configuración local. Antes de cualquier cambio destructivo debe realizarse inventario local y copia de seguridad verificable.

### B1 — La regla fundamental puede fallar sin abortar el arranque

`orquestacion/arranque.py`, función `aplicar_regla_fundamental()`, captura excepciones de `enforce_fundamental_rule()` y solo registra el error. Después, `preparar_runtime()` continúa hacia la verificación de mercado y el bucle.

**Riesgo:** una protección considerada fundamental podría no aplicarse y el arranque continuar. Debe reproducirse en entorno aislado y definirse la política de fallo seguro antes de modificarlo.

### B2 — Gestión de errores del bootstrap de compatibilidad

`orquestacion/componentes_base.py`, `ejecutar_bootstrap_sistema()`, captura excepciones y devuelve `{}` para continuar con inicialización manual.

Además, `SystemBootstrap.initialize_system()` devuelve un contexto con `components` vacío en el código inspeccionado.

**Riesgo:** errores de inicialización pueden quedar reducidos a logs y el sistema continuar por una ruta alternativa. Debe documentarse qué fallos son recuperables y cuáles deben detener el arranque.

### B3 — Doble implementación del exchange simulado

`core/simulated_exchange_client.py` y `l1_operational/simulated_exchange_client.py` mantienen singletons independientes.

**Riesgo:** estados de exchange divergentes si se mezclan imports. Requiere mapa de imports y prueba de identidad del cliente usado por OrderManager, Gateway y cartera.

### B4 — Dos sistemas de estado

`system/state_coordinator.py` y `core/state_manager.py` coexisten. La ruta activa usa el primero, pero quedan módulos legacy que usan el segundo.

**Riesgo:** lecturas de estado contradictorias en componentes no migrados. Se requiere mapa de consumidores y pruebas de consistencia.

### B5 — Configuración de dependencias no alineada

`requirements.txt` indica que las versiones exactas están en `requirements-lock.txt`, pero el árbol contiene `requirements/lock.txt`. No se encontró un `requirements-lock.txt` en la raíz.

Además, `requirements/lock.txt` declara que fue generado en Linux con Python 3.12.3, mientras que `requirements.txt` utiliza rangos abiertos. Debe verificarse la reproducibilidad en Windows y en el entorno objetivo antes de la Fase 1.

### B6 — Recogida de tests contradictoria con la documentación

`pytest.ini` configura `testpaths` con `tests`, pero también añade:
- `core/test_portfolio_rebalancer.py`
- `hacienda/test_tax_tracker.py`
- `l2_tactic/test_grok_models.py`
- `l2_tactic/test_tight_range_handler.py`

La documentación de `README.md` afirma que `tests/` es la única suite oficial y activa y recomienda indicar explícitamente esa ruta. La configuración de pytest no coincide con esa afirmación. No se ha ejecutado pytest para determinar el efecto exacto.

### B7 — Política LIVE implementada, no deshabilitada por completo en código

`.env.example` mantiene PAPER como predeterminado y LIVE deshabilitado. Sin embargo, `orquestacion/seguridad_modo.py` contiene una ruta que permite LIVE si se configuran expresamente `PAPER_MODE=false` y `HRM_ENABLE_LIVE_TRADING=true`, seguida de una espera de confirmación.

No se ha cambiado esa política. Para esta auditoría y las fases autorizadas debe mantenerse PAPER; no debe probarse LIVE.

### B8 — Apagado y fallos de arranque requieren prueba

`orquestacion/apagado.py` coordina `STOPPING`, shutdown global y `STOPPED`. El camino de apagado depende de la adquisición del runtime y de los recursos registrados. Deben probarse fallos antes y después del ensamblado y comprobarse que un arranque rechazado no apaga otra instancia.

---

## 11. Dependencias y configuración

Archivos revisados:

- `requirements.txt`
- `requirements/lock.txt`
- `requirements/desarrollo.txt`
- `requirements/opcional.txt`
- `frontend/package.json`
- `frontend/package-lock.json`
- `.env.example`

Hallazgos:

- `requirements.txt` declara Python objetivo 3.12 en sus comentarios.
- El manifiesto de backend usa varios rangos `>=`.
- Existe lock Python en `requirements/lock.txt`.
- Existe lock npm en `frontend/package-lock.json`.
- `frontend/package.json` declara Node `>=20` y npm `>=10`, con `packageManager` `npm@10.9.2`.
- El frontend dispone de scripts `typecheck`, `test`, `build` y `lint`.
- `.env.example` tiene valores PAPER seguros por defecto.
- `.env.example` documenta variables avanzadas que pueden sobrescribir el modo en otra capa; hay que revisar las fuentes de configuración antes de consolidarlas.

No se ha instalado ninguna dependencia ni se ha comprobado compatibilidad real en un entorno limpio.

---

## 12. Frontend

La aplicación está en `frontend/` y utiliza React, TypeScript, Vite, Vitest, React Query y Zustand.

Se identifican:
- Cliente API en `frontend/src/api/`.
- Hooks en `frontend/src/hooks/`.
- Estado en `frontend/src/estado/`.
- Componentes en `frontend/src/componentes/`.
- Páginas en `frontend/src/paginas/`.
- Tests distribuidos por API, dominio, hooks y componentes.
- Lockfile npm presente.

No se ha ejecutado `npm ci`, `npm run typecheck`, `npm test` ni `npm run build`. La compatibilidad real entre contratos backend/frontend permanece pendiente.

---

## 13. Backtesting, ML/RL y sentimiento

Existen carpetas y scripts de backtesting, entrenamiento, modelos e integración RL/ML. También existe `sentiment/sentiment_manager.py`.

La existencia de módulos no demuestra que:
- Los modelos estén disponibles y carguen.
- Los proveedores externos estén autenticados.
- Los datos tengan cobertura suficiente.
- Los resultados influyan realmente en decisiones del runtime.
- El backtesting evite look-ahead bias, leakage o costes omitidos.

Debe trazarse cada integración hasta el punto de consumo en L2/L3 y validarse por separado.

---

## 14. Tests disponibles

Tests principales encontrados:

- `tests/test_runtime_lifecycle.py`
- `tests/test_orderflow_fix.py`
- `tests/test_l1_diagnostic.py`
- `tests/test_diagnostico_l1.py`
- `tests/unit/test_bootstrap_configuracion.py`
- `tests/unit/test_orquestacion_arranque.py`
- `tests/unit/test_orquestacion_bucle.py`
- `tests/unit/test_orquestacion_integracion.py`
- `tests/unit/test_orquestacion_recuperacion_balances.py`
- `tests/unit/test_orquestacion_seguridad_modo.py`
- `tests/unit/test_perfil_datos.py`
- `tests/unit/test_preparar_sesion.py`
- `tests/unit/test_simulated_exchange_client.py`

Hay pruebas específicas para:
- Adquisición concurrente del runtime.
- Transiciones de estado.
- Fallos y recuperación del coordinador.
- Aislamiento de rutas PAPER.
- Limpieza selectiva.
- Migración y reintentos parciales.
- Exchange simulado.

**Estado:** tests localizados, no ejecutados. No se declara ningún resultado de pytest.

Comando de validación que debe ejecutarse en el entorno local, sin iniciar el bot:

```powershell
python -m pytest --collect-only tests/ -q
python -m pytest tests/ -v
```

Debe comprobarse aparte el alcance global de `pytest.ini`, ya que actualmente incluye rutas fuera de `tests/`.

---

## 15. Lista verificable de tareas pendientes

### Prioridad inmediata — antes de tocar lógica

1. [ ] Congelar SHA `c7a2b49fa29bc0fe2ff79f4b83c641a6a87711b4` como línea base de auditoría.
2. [ ] En la máquina local, comprobar `git rev-parse HEAD` y `git status --short`.
3. [ ] Inventariar sin modificar `data/paper/persistente/`, `data/paper/limpia/`, `persistent_state/` y logs.
4. [ ] Crear copia de seguridad verificable de los datos locales antes de cualquier intervención.
5. [ ] Confirmar el valor efectivo del modo de sesión sin invocar limpieza ni reinicio.
6. [ ] Probar en entorno temporal el comportamiento de fallo de la regla fundamental.
7. [ ] Revisar el fallback del bootstrap y establecer qué errores deben ser fatales.

### Arquitectura y ejecución

8. [ ] Trazar imports reales de los dos clientes `SimulatedExchangeClient`.
9. [ ] Trazar todos los consumidores de `core.state_manager` y `system.state_coordinator`.
10. [ ] Confirmar el gateway único en el flujo real de órdenes.
11. [ ] Probar sincronización Exchange → PortfolioManager → persistencia.
12. [ ] Trazar el uso real de `MessageBus` en el runtime activo.
13. [ ] Probar apagado normal, interrupción, error de bootstrap y doble arranque.
14. [ ] Comprobar productores de eventos WebSocket por tipo.

### Configuración y validación

15. [ ] Resolver la discrepancia `requirements-lock.txt` / `requirements/lock.txt`.
16. [ ] Revisar dependencias obligatorias frente a opcionales.
17. [ ] Resolver la contradicción entre `pytest.ini` y la política documental de tests.
18. [ ] Ejecutar suite Python y registrar versión, comandos, duración y resultado.
19. [ ] Ejecutar `npm ci`, typecheck, tests y build.
20. [ ] Validar arranque y apagado en PAPER con datos de prueba aislados.
21. [ ] Documentar contratos API/frontend y seguridad.

---

## 16. Orden recomendado de implementación

No se recomienda comenzar modificando L1, L2 o L3.

Orden seguro:

1. **Cerrar la auditoría de datos locales:** comprobar perfiles y backups sin borrar ni migrar.
2. **Resolver bloqueantes de seguridad de arranque:** regla fundamental y errores del bootstrap.
3. **Consolidar el mapa de runtime:** separar módulos activos de rutas legacy.
4. **Verificar estado global:** una instancia, transiciones y reflejo en API.
5. **Verificar ejecución PAPER:** Gateway, validación, riesgo, Exchange y cartera.
6. **Validar persistencia y reinicio:** pruebas de integración con directorios temporales.
7. **Estabilizar dependencias y tests.**
8. **Validar frontend y WebSockets.**
9. **Solo después, autorizar la siguiente fase.**

---

## 17. Límites de esta auditoría

Esta auditoría es estática y remota. No se ha tenido acceso a:
- El contenido de los archivos locales ignorados por Git.
- El entorno virtual instalado en Windows.
- Variables reales de `.env`.
- Saldos actuales del exchange simulado local.
- Logs locales completos.
- Servicios externos o credenciales.
- Ejecución real del bot o del frontend.

No se ha modificado el repositorio ni se ha ejecutado ningún procedimiento que pueda alterar datos.

## 18. Decisión

**Fase 0: auditoría estática avanzada completada; aceptación integral pendiente.**

La base del repositorio está identificada y se han localizado componentes activos, duplicidades y bloqueantes. No debe iniciarse todavía la Fase 1 hasta cerrar la comprobación de datos locales y validar los bloqueantes de seguridad y configuración.

**No se ha modificado código, estrategia, señales, indicadores, riesgo, configuración PAPER/LIVE ni datos.**

Se requiere autorización expresa para pasar a cualquier modificación.
