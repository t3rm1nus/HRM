# INFORME FASE 1 — Estabilización técnica de HRM

Fecha de validación: 2026-12-03
Entorno: Linux, Python 3.12.3, Node 22.23.5, npm 10.9.9, pandas 3.1.2, torch 2.15.0.
Alcance: sin cambios en estrategias, señales, indicadores, dimensionamiento, gestión de riesgo ni modo PAPER. LIVE sigue deshabilitado.

## 1. Resultados de validación

| Validación | Comando | Resultado |
|---|---|---|
| Compilación Python | `python -m compileall -q -x "node_modules\|frontend\|\.git" .` | OK (antes fallaba `archived/original_main.py`) |
| Dependencias | `pip check` | OK |
| Tests Python | `python -m pytest -q` | 428 passed (antes de los cambios: 109) |
| Instalación frontend | `npm ci` | OK |
| Typecheck frontend | `npm run typecheck` | OK |
| Tests frontend | `npm test` / `npm run test:msw` | 29 ficheros, 171 tests, OK en ambos |
| Lint frontend | `npm run lint` | OK |
| Build frontend | `npm run build` | OK |
| Arranque API | `uvicorn api.app:app` | 200 en `/health`, `/version`, `/status`, `/operaciones`, `/sesion/modo`, `/mercado/simbolos`; CORS correcto |
| Arranque frontend | `vite preview` | 200 en `/` |
| Arranque/apagado runtime | `python main.py` | Ver sección 4 |

`/portfolio` devuelve 503 con la API sola: es intencionado (`api/app.py`, «La cartera aún no está inicializada») mientras no hay runtime.

## 2. Defectos corregidos

### 2.1 Incompatibilidad con pandas 3 (`fillna(method=...)`)
- Causa: pandas 3 eliminó el argumento `method` de `fillna`. El `lock.txt` ya registraba pandas 3.1.1.
- Efecto: `calculate_regime_features` capturaba la excepción y el clasificador L3 degradaba en silencio (`'bollinger_upper'` inexistente).
- Corrección: 13 llamadas sustituidas por `.ffill()` / `.bfill()` (misma semántica; válido en pandas 2 y 3) en `l3_strategy/regime_features.py`, `data/loaders.py`, `comms/data_validation.py`, `core/feature_engineering.py` y `ml_training/train_grok_ultra_optimized.py`.
- **Impacto en PAPER:** no se modifica ningún umbral ni fórmula, pero el L3 pasa de degradado a funcional, por lo que sus señales pueden diferir de las observadas hasta ahora. Revisar antes de integrar.
- Tests: `tests/unit/test_compatibilidad_pandas.py` (datos sintéticos con semilla fija, identificados como tales; incluye guarda estática contra reintroducir `fillna(method=)`).

### 2.2 Apagado con `CancelledError`
- Causa: `system/shutdown_manager._cancel_pending_tasks` cancelaba todas las tareas, incluida la del servidor Uvicorn.
- Corrección: `registrar_tarea_protegida()` y `_seleccionar_tareas_cancelables()` en `system/shutdown_manager.py`; `main.py` registra `tarea_api`.
- Tests: `tests/unit/test_apagado_tareas_protegidas.py` (tareas asyncio reales, sin mocks).

### 2.3 Manifiestos de dependencias
- `scipy`, `stable-baselines3` y `gymnasium` pasan de opcionales a obligatorios en `requirements.txt`. Verificado bloqueando cada módulo: sin `scipy` falla `MarketRegimeClassifier`; los modelos L2 `.zip` son PPO de SB3.
- `scikit-learn` (imports protegidos con `try`) y `yfinance` (sin uso en producción) siguen en `requirements/opcional.txt`.
- Los manifiestos de `l1_operational/` y `l2_tactic/` ya delegaban en el raíz.
- `requirements/lock.txt` sigue siendo solo un registro de un entorno Linux/Python 3.12.3, no un lock multiplataforma.

### 2.4 Otros
- `archived/original_main.py` estaba en UTF-16 (rompía `compileall`); reconvertido a UTF-8 sin cambiar su contenido textual (se normalizaron los finales de línea CRLF a LF).
- `.env.example`: documentadas las variables `L2_*`, `L3_ENVIRONMENT`, `HRM_MODE` y `SYMBOLS` (comentadas, sin valores inventados). Las variables `BINANCE_TESTNET`, `DISABLE_BTC_ETH_SYNC` y `TF_*` las fija el propio código.
- CI (`.github/workflows/fase1.yml`): añadido paso «Compilar código Python».
- Rutas absolutas: no se encontraron en el código (solo falsos positivos).

## 3. Limitaciones conocidas (no resueltas, identificadas)

### 3.1 Artefacto requerido no versionado
`models/L2/claude.zip` no está en el repositorio (`models/` figura en `.gitignore`). Un clon limpio arranca hasta la carga del modelo L2 y falla rápido con `Failed to load FinRL model: models/L2/claude.zip`. No se simula el modelo. Hay que distribuirlo por un canal aparte y documentarlo.

### 3.2 Tests históricos fuera de `testpaths`
`pytest.ini` limita la suite a `tests/`. Doce ficheros adicionales no se ejecutan; resultado al lanzarlos a mano (25 passed, 7 failed, 23 errors antes de corregir pandas; tras corregirlo, el clasificador de régimen queda en 1 fallo):

| Fichero | Estado | Causa |
|---|---|---|
| `l2_tactic/tests/*` (6 ficheros) | 23 errores / fallos | `conftest.py` parchea `AIModelIntegration`, clase inexistente (hoy `AIModelWrapper`); además requieren `claude.zip` y usan firmas antiguas de constructores |
| `l1_operational/test_clean_l1.py` | 4 fallos | `OrderManager()` ahora exige `state_manager` y `portfolio_manager` |
| `l3_strategy/test_regime_classifier.py` | 1 fallo (`test_tight_range_detection`) | El test espera `bb_width < 4 %`; el clasificador usa `tight_bb_width = 0.004`. Es un umbral de trading y no se modifica |
| Resto (`hacienda`, `core/test_portfolio_rebalancer.py`, `l2_tactic/test_*`) | pasan | — |

Se decidió no reescribirlos en esta fase para no tocar lógica de trading ni inventar modelos.

### 3.3 Validación del runtime completo
El sandbox no tiene acceso a Binance, por lo que el feed de mercado reintenta sin éxito; y falta `claude.zip` (3.1). El runtime completo con datos reales **no** se ha validado aquí.

## 4. Arranque y apagado del runtime (`python main.py`)
Con `.env` derivado de `.env.example` (PAPER, LIVE desactivado): API integrada, `OrderFlowCapture` y `StateCoordinator` inician; el fallo por `claude.zip` (3.1) dispara un apagado ordenado. Tras la corrección 2.2: código de salida 0 y sin traceback (antes: `CancelledError` sin capturar). Queda una mención de `CancelledError` en el log que no se ha analizado.

## 5. Criterios de aceptación

| Criterio | Estado |
|---|---|
| Backend arranca correctamente | Parcial: API y runtime arrancan; el runtime completo requiere `claude.zip` (3.1) |
| Frontend instala y compila | Cumplido |
| Tests ejecutables pasan o fallos identificados | Cumplido (sección 3.2) |
| Dependencias reproducibles | Cumplido en manifiestos; lock multiplataforma pendiente |
| Sin cambios accidentales de trading | Un cambio deliberado de compatibilidad (2.1), señalado arriba |
