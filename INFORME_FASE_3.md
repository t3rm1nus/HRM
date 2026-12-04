# INFORME_FASE_3.md

## Estado

**Implementación parcial completada; aceptación técnica pendiente de prueba de integración externa.**

La fase se ha trabajado sobre el ZIP `HRM-master (7).zip` recibido. No se han modificado estrategias, indicadores de trading ni lógica de ejecución de órdenes. No se han añadido llamadas para ejecutar órdenes reales.

## Cambios realizados

### Fuente de mercado

- `l1_operational/binance_client.py`
  - PAPER no crea un cliente CCXT autenticado.
  - La consulta pública REST continúa usando Binance Spot (`api.binance.com`) mediante sesión HTTP asíncrona.
  - CCXT pasa a ser opcional para poder iniciar el camino PAPER de datos públicos sin depender de sus funciones privadas.
- `l1_operational/data_feed.py`
  - Se elimina el cliente CCXT duplicado y su fallback silencioso.
  - DataFeed usa BinanceClient como fuente REST única.
  - Los snapshots se identifican como `source=BINANCE`, `data_type=HISTORICAL` e incluyen `received_at`.
  - No se convierten errores de conexión en DataFrames con precios inventados.
  - Se rechazan snapshots cuya última vela cerrada supera dos intervalos de temporalidad.
- `l1_operational/market_data_validation.py` (nuevo)
  - Normaliza OHLCV, timestamps UTC y metadatos.
  - Rechaza valores no numéricos, NaN, infinitos, precios no positivos, volumen negativo, OHLC inconsistente, timestamps inválidos, duplicados, desorden y huecos.
  - Descarta velas aún abiertas.
  - No interpola ni rellena datos de mercado.
- `l1_operational/realtime_loader.py`
  - El snapshot REST reutiliza DataFeed/BinanceClient.
  - WebSocket público Binance por símbolo y temporalidad.
  - Reconexión con backoff exponencial.
  - Estado explícito `CONNECTED` / `DISCONNECTED`, marca de última recepción y comprobación de antigüedad.
  - Solo publica velas cerradas y validadas en `market.data`.
  - Elimina `simulate_realtime_data`; no existe fallback de precios sintéticos.
- `l1_operational/bus_adapter.py`
  - Corrige el contrato de MessageBus: publicación con `Message(topic, payload)` y suscripciones asíncronas.
  - Añade cola de eventos de mercado.
  - El camino de ausencia de DataLoader deja de anunciar datos simulados.
- `comms/data_validation.py`
  - `validate_ohlcv_data()` deja de interpolar, hacer forward-fill o asignar precios/volúmenes por defecto. Los datos inválidos generan error.

## Contrato de datos

Los snapshots y eventos identifican:

- `source`: `BINANCE`
- `data_type`: `HISTORICAL` o `REALTIME`
- `symbol`
- `timeframe`
- `timestamp`: apertura de vela, UTC
- `received_at`: recepción local, UTC
- `is_closed`
- `latency_ms` en eventos WebSocket

Los datos de test deben permanecer en tests y no se introducen en el flujo normal. No se ha implementado persistencia/caché de mercado en esta fase; por tanto, no hay una ruta que presente caché como datos actuales.

## Pruebas ejecutadas

Comando:

```bash
pytest -q tests/unit/test_market_data_phase3.py tests/unit/test_binance_client_configuracion.py tests/unit/test_realtime_loader_velas.py
```

Resultado:

**24 passed**

También se ejecutó `py_compile` sobre los módulos Python modificados: compilación correcta.

Cobertura añadida: respuesta válida, respuesta vacía, excepción de conexión, reconexión, datos obsoletos, vela incompleta, duplicados, huecos, timestamp inválido, OHLC inválido, símbolo/temporalidad incompatibles, PAPER sin credenciales privadas y publicación de evento cerrado en MessageBus.

## Limitaciones y validación pendiente

1. No se ha ejecutado una prueba de integración contra Binance en vivo desde este entorno. La suite utiliza clientes y transporte simulados en tests; no certifica disponibilidad externa, latencia real ni permisos de red.
2. No se ha ejecutado la suite completa del repositorio. Solo se ejecutaron los dos módulos de regresión existentes relacionados y la nueva suite de Fase 3.
3. Debe revisarse en el entorno de ejecución la inicialización de `RealTimeDataLoader` y `BusAdapterAsync` desde el bootstrap principal, porque el repositorio contiene varios puntos de creación de feeds/loaders y el ZIP muestra rutas de inicialización heredadas. Esta entrega no declara que toda la aplicación esté integrada de extremo a extremo.
4. La validación estricta rechaza una serie OHLCV si detecta un hueco. No rellena huecos automáticamente.
5. El estado del WebSocket y `datos_actualizados()` permiten detectar antigüedad de recepción. Los consumidores deben consultar ese estado antes de utilizar el stream; no se ha cambiado el comportamiento de las estrategias.

## Criterio de seguridad

Si Binance no responde, devuelve datos vacíos, inválidos o desactualizados, el feed no genera precios alternativos. La ausencia de datos se mantiene como ausencia/error y debe impedir el consumo de ese snapshot.

**No se avanza a la Fase 4.**
