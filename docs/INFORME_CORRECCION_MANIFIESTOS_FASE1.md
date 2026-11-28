# Intervención Fase 1 — Manifiestos de dependencias

## Alcance

Corrección limitada a las rutas y referencias de los manifiestos pip. No se modifican
estrategias, señales, parámetros de riesgo, datos PAPER ni configuración LIVE.

## Cambios

- `l2_tactic/requirements.txt`: corrige la inclusión de dependencias opcionales hacia
  `requirements/opcional.txt`.
- `requirements/opcional.txt`: corrige el comando de instalación documentado.
- `requirements.txt`: elimina la referencia a `requirements-lock.txt`, que no existe,
  y aclara que `requirements/lock.txt` es un registro específico de Linux/Python 3.12.3,
  no un lock universal.
- `l2_tactic/requeriments.txt`: conserva compatibilidad con el nombre histórico y
  redirige al manifiesto correcto, evitando mantener dependencias duplicadas y obsoletas.
- `requirements/desarrollo.txt`: corrige la ruta relativa al manifiesto base.
- `tests/test_manifiestos_dependencias.py`: añade pruebas de regresión para comprobar
  que los manifiestos incluidos existen y que no se anuncia un lock inexistente.

## Validación

La prueba añadida es estática y no instala paquetes. La instalación real y la ejecución
completa de la suite deben realizarse en el entorno Python del proyecto. No se declara
validada una instalación Windows ni el arranque integral del backend por el mero hecho
 de que las rutas de los manifiestos sean correctas.

## Seguridad y datos

No se habilita LIVE. No se modifica ni se limpia ningún directorio PAPER. Los cambios
se limitan a manifiestos, una prueba de regresión y este informe.
