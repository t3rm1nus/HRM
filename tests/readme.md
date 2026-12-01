# Suite oficial de pruebas Python de HRM

La suite mantenida para la validación ordinaria de Fase 1 está en `tests/`.
La configuración de `pytest.ini` limita expresamente la recopilación a ese
directorio. Los tests históricos que permanecen en otros paquetes no se
incorporan automáticamente a esta suite.

## Requisitos

- Python 3.10.
- Entorno virtual del proyecto activado.
- Dependencias instaladas con `python -m pip install -r requirements/desarrollo.txt`.

## Ejecución

Desde la raíz del repositorio:

```powershell
python -m pip check
python -m pytest --collect-only -q
python -m pytest -q
```

Para ejecutar también las comprobaciones del frontend:

```powershell
.\scriptsalidar_fase1.ps1
```

El script ejecuta `npm ci` y las comprobaciones definidas en `frontend/package.json`.
No inicia `main.py`, no activa una sesión de trading y no requiere credenciales
de exchange.

## Límites y seguridad de las pruebas

- Las pruebas automatizadas de esta suite deben ser aisladas y no operar con
  cuentas ni fondos reales.
- Los tests de almacenamiento deben utilizar directorios temporales (`tmp_path`).
- El singleton del exchange simulado se reinicia mediante `tests/conftest.py`.
- `tests/test_l1_diagnostic.py` contiene el diagnóstico manual L1; no debe
  ejecutarse como parte de CI.
- `tests/test_orderflow_fix.py` es un diagnóstico manual que puede consultar
  Binance y borrar CSV de su directorio de salida. No se debe ejecutar en CI
  ni utilizar como prueba automatizada.
- La presencia de un test no certifica por sí sola el flujo completo de HRM.

## Alcance actual

La suite incluye comprobaciones de:

- Manifiestos y rutas de dependencias.
- Configuración de bootstrap.
- Estado y ciclo de vida del runtime.
- Orquestación y recuperación.
- Política de seguridad del modo PAPER/LIVE.
- Perfiles PAPER y migración de datos.
- Exchange simulado y reinicio de balances e historiales.

## Pruebas históricas

Los tests antiguos que se encuentran fuera de `tests/` se conservan como
referencia, pero no forman parte de la suite oficial de Fase 1. Su incorporación
futura requiere revisar su vigencia, aislamiento y dependencias antes de
añadirlos a `pytest.ini`.
