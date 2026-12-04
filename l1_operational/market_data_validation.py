"""Validación estricta de velas de mercado; nunca repara precios inventando valores."""

from datetime import datetime, timezone
import math

import pandas as pd

from core.logging import logger

COLUMNAS = ["open", "high", "low", "close", "volume"]
DURACIONES_MS = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000,
    "30m": 1_800_000, "1h": 3_600_000, "2h": 7_200_000,
    "4h": 14_400_000, "6h": 21_600_000, "8h": 28_800_000,
    "12h": 43_200_000, "1d": 86_400_000, "3d": 259_200_000,
    "1w": 604_800_000,
}


def validar_ohlcv(datos, simbolo, temporalidad, origen="HISTORICAL"):
    """Valida estructura, valores, cronología y cierre de velas Binance."""
    columnas = ["open_time", *COLUMNAS]
    vacio = pd.DataFrame(columns=COLUMNAS)
    if temporalidad not in DURACIONES_MS or not isinstance(datos, (list, tuple, pd.DataFrame)):
        raise ValueError("Temporalidad o estructura OHLCV no válida")
    if len(datos) == 0:
        return vacio
    df = datos.copy() if isinstance(datos, pd.DataFrame) else pd.DataFrame(datos)
    if set(columnas).issubset(df.columns):
        df = df[columnas].copy()
    elif len(df.columns) >= 6:
        df = df.iloc[:, :6].copy()
        df.columns = columnas
    else:
        raise ValueError("Respuesta OHLCV incompleta")

    marcas = pd.to_numeric(df["open_time"], errors="coerce")
    if marcas.isna().any() or (marcas <= 0).any():
        raise ValueError("Timestamp OHLCV inválido")
    df["open_time"] = marcas.astype("int64")
    if df["open_time"].duplicated().any():
        raise ValueError("Velas duplicadas")
    if not df["open_time"].is_monotonic_increasing:
        raise ValueError("Secuencia temporal desordenada")
    duracion = DURACIONES_MS[temporalidad]
    diferencias = df["open_time"].diff().dropna()
    if not diferencias.empty and (diferencias != duracion).any():
        raise ValueError("Hueco temporal detectado en OHLCV")

    for columna in COLUMNAS:
        df[columna] = pd.to_numeric(df[columna], errors="coerce")
        if df[columna].isna().any() or not df[columna].map(math.isfinite).all():
            raise ValueError(f"Valor no numérico o no finito en {columna}")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Precios deben ser positivos")
    if (df["volume"] < 0).any():
        raise ValueError("Volumen negativo")
    if (df["high"] < df[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("Máximo OHLC inconsistente")
    if (df["low"] > df[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("Mínimo OHLC inconsistente")

    ahora_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    # La última vela REST puede estar abierta: no se entrega a los modelos.
    df = df.loc[df["open_time"] + duracion <= ahora_ms].copy()
    if df.empty:
        return vacio
    df["timestamp"] = pd.to_datetime(df.pop("open_time"), unit="ms", utc=True)
    df = df.set_index("timestamp")
    df.index.name = "timestamp"
    df.attrs.update({
        "source": "BINANCE",
        "data_type": origen,
        "symbol": simbolo,
        "timeframe": temporalidad,
        "received_at": datetime.now(timezone.utc).isoformat(),
        "is_closed": True,
    })
    return df
