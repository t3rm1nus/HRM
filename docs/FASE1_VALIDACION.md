# Fase 1 — Protocolo de validación y cierre

## Objetivo

Cerrar la estabilización técnica de HRM sin modificar estrategias, señales,
indicadores, parámetros de riesgo ni comportamiento de ejecución. La validación
automatizada se limita a pruebas aisladas y al entorno PAPER.

## Cambios incluidos en este paquete

1. `pytest.ini` limita la recopilación oficial al directorio `tests/`.
2. `.github/workflows/fase1.yml` añade validación automática para Python 3.10
   en Windows y Node.js 22 en Ubuntu.
3. `scripts/validar_fase1.ps1` ejecuta la misma batería desde Windows.
4. `tests/readme.md` documenta la suite, sus límites y los diagnósticos manuales.

## Comprobaciones automáticas

### Backend

- Instalación de dependencias de desarrollo en CI.
- `python -m pip check`.
- `python -m pytest --collect-only -q`.
- `python -m pytest -q`.

### Frontend

- `npm ci`.
- `npm run typecheck`.
- `npm test`.
- `npm run test:msw`.
- `npm run lint`.
- `npm run build`.

## Ejecución local en Windows

Con el entorno virtual Python 3.10 activado, desde la raíz:

```powershell
.\scriptsalidar_fase1.ps1
```

El script instala las dependencias del frontend mediante `npm ci`. No instala
ni actualiza automáticamente las dependencias Python: utiliza el entorno
virtual ya preparado. No ejecuta `main.py`, no conecta con un exchange y no
realiza operaciones de trading.

## Advertencia sobre diagnósticos manuales

`tests/test_orderflow_fix.py` no es una prueba automatizada inocua: su ejecución
manual puede realizar consultas a Binance y borrar CSV de su directorio de
salida. Por ese motivo no se invoca desde pytest ni desde CI. `tests/test_l1_diagnostic.py`
también es una herramienta manual y no forma parte de la suite automatizada.

## Criterios para cerrar Fase 1

- [ ] La suite Python se recopila sin errores.
- [ ] Todas las pruebas Python pasan en el entorno Windows/Python 3.10.
- [ ] `pip check` no detecta dependencias rotas.
- [ ] `npm ci` termina correctamente.
- [ ] TypeScript, Vitest normal, Vitest con MSW y ESLint pasan.
- [ ] El build de producción termina correctamente.
- [ ] El workflow de GitHub Actions queda en verde en `master`.
- [ ] Se completa la prueba manual PAPER de persistencia y aislamiento entre
      PERSISTENTE y LIMPIA tras reinicios.
- [ ] Se completa la prueba manual de arranque, parada y reinicio del runtime.
- [ ] Se revisan los avisos y errores restantes y se documentan los que no
      pertenecen al alcance de esta fase.

## Estado de evidencia

Este paquete configura las comprobaciones, pero no afirma que hayan pasado.
La ejecución local y el primer resultado verde de GitHub Actions son evidencias
necesarias antes de declarar cerrada la fase.

El informe histórico `docs/fase1_pytest.txt` corresponde a una ejecución
anterior y no debe utilizarse como resultado de la versión actual.
