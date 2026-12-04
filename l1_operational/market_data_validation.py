
"""Validación estricta de velas de mercado; nunca inventa ni repara precios."""

from datetime import datetime, timezone
import math

import pandas as pd

from core.logging import logger


COLUMNAS = ["open", "high", "low", "close", "volume"]

DURACIONES_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "8h": 28_800_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
    "3d": 259_200_000,
    "1w": 604_800_000,
}

ORIGENES_VALIDOS = {
    "HISTORICAL",
    "REALTIME",
}


def _dataframe_vacio():
    """Devuelve un DataFrame vacío con estructura OHLCV consistente."""
    df = pd.DataFrame(columns=COLUMNAS)
    df.index = pd.DatetimeIndex([], tz="UTC", name="timestamp")
    return df


def _normalizar_estructura(datos):
    """
    Normaliza los formatos admitidos:

    - DataFrame con open_time, open, high, low, close, volume.
    - DataFrame con timestamp, open, high, low, close, volume.
    - Filas posicionales Binance con al menos seis campos.
    """

    columnas_ohlcv = COLUMNAS

    if isinstance(datos, pd.DataFrame):
        df = datos.copy()

        if {"open_time", *columnas_ohlcv}.issubset(df.columns):
            df = df[
                ["open_time", *columnas_ohlcv]
            ].copy()

        elif {"timestamp", *columnas_ohlcv}.issubset(df.columns):
            df = df[
                ["timestamp", *columnas_ohlcv]
            ].copy()
            df = df.rename(columns={"timestamp": "open_time"})

        elif len(df.columns) >= 6:
            df = df.iloc[:, :6].copy()
            df.columns = [
                "open_time",
                *columnas_ohlcv,
            ]

        else:
            raise ValueError(
                "Respuesta OHLCV incompleta: "
                "se necesitan timestamp/open_time y cinco campos OHLCV"
            )

    else:
        df = pd.DataFrame(datos)

        if len(df.columns) < 6:
            raise ValueError(
                "Respuesta OHLCV incompleta: "
                "se necesitan al menos seis campos"
            )

        df = df.iloc[:, :6].copy()
        df.columns = [
            "open_time",
            *columnas_ohlcv,
        ]

    return df


def validar_ohlcv(
    datos,
    simbolo,
    temporalidad,
    origen="HISTORICAL",
):
    """
    Valida estructura, valores, cronología y cierre de velas Binance.

    No:
    - Inventa precios.
    - Rellena huecos temporales.
    - Corrige valores incorrectos.
    - Convierte datos inválidos en datos válidos.

    Devuelve exclusivamente velas cerradas.
    """

    if temporalidad not in DURACIONES_MS:
        raise ValueError(
            f"Temporalidad no soportada por el validador: {temporalidad}"
        )

    if not isinstance(datos, (list, tuple, pd.DataFrame)):
        raise ValueError(
            "Estructura OHLCV no válida"
        )

    if origen not in ORIGENES_VALIDOS:
        raise ValueError(
            f"Origen de datos no permitido: {origen}"
        )

    if not isinstance(simbolo, str) or not simbolo.strip():
        raise ValueError("Símbolo no válido")

    simbolo = simbolo.strip().upper()

    if len(datos) == 0:
        return _dataframe_vacio()

    df = _normalizar_estructura(datos)

    # --------------------------------------------------------------
    # TIMESTAMPS
    # --------------------------------------------------------------

    marcas = pd.to_numeric(
        df["open_time"],
        errors="coerce",
    )

    if marcas.isna().any():
        raise ValueError(
            "Timestamp OHLCV no numérico o ausente"
        )

    if not marcas.map(math.isfinite).all():
        raise ValueError(
            "Timestamp OHLCV no finito"
        )

    if (marcas <= 0).any():
        raise ValueError(
            "Timestamp OHLCV inválido"
        )

    if (marcas % 1 != 0).any():
        raise ValueError(
            "Timestamp OHLCV debe expresarse en milisegundos enteros"
        )

    df["open_time"] = marcas.astype("int64")

    if df["open_time"].duplicated().any():
        raise ValueError(
            "Se han detectado velas duplicadas"
        )

    if not df["open_time"].is_monotonic_increasing:
        raise ValueError(
            "La secuencia temporal OHLCV está desordenada"
        )

    duracion = DURACIONES_MS[temporalidad]

    diferencias = df["open_time"].diff().dropna()

    if not diferencias.empty and (diferencias != duracion).any():
        raise ValueError(
            "Hueco temporal detectado en OHLCV: "
            "las velas no son consecutivas"
        )

    # --------------------------------------------------------------
    # VALORES NUMÉRICOS
    # --------------------------------------------------------------

    for columna in COLUMNAS:
        df[columna] = pd.to_numeric(
            df[columna],
            errors="coerce",
        )

        if df[columna].isna().any():
            raise ValueError(
                f"Valor ausente o no numérico en {columna}"
            )

        if not df[columna].map(math.isfinite).all():
            raise ValueError(
                f"Valor no finito en {columna}"
            )

    precios = df[
        ["open", "high", "low", "close"]
    ]

    if (precios <= 0).any().any():
        raise ValueError(
            "Los precios OHLC deben ser positivos"
        )

    if (df["volume"] < 0).any():
        raise ValueError(
            "Se ha detectado volumen negativo"
        )

    # --------------------------------------------------------------
    # COHERENCIA OHLC
    # --------------------------------------------------------------

    maximos_minimos = df[
        ["open", "close", "low"]
    ].max(axis=1)

    if (df["high"] < maximos_minimos).any():
        raise ValueError(
            "Máximo OHLC inconsistente"
        )

    minimos_maximos = df[
        ["open", "close", "high"]
    ].min(axis=1)

    if (df["low"] > minimos_maximos).any():
        raise ValueError(
            "Mínimo OHLC inconsistente"
        )

    # --------------------------------------------------------------
    # DESCARTAR VELAS ABIERTAS
    # --------------------------------------------------------------

    ahora_ms = int(
        datetime.now(timezone.utc).timestamp() * 1000
    )

    # Binance utiliza el instante de apertura como timestamp.
    # Solo se aceptan velas cuya duración haya finalizado.
    cierre_estimado_ms = (
        df["open_time"] + duracion
    )

    df = df.loc[
        cierre_estimado_ms <= ahora_ms
    ].copy()

    if df.empty:
        return _dataframe_vacio()

    # --------------------------------------------------------------
    # RESULTADO NORMALIZADO
    # --------------------------------------------------------------

    df["timestamp"] = pd.to_datetime(
        df.pop("open_time"),
        unit="ms",
        utc=True,
    )

    df = df.set_index("timestamp")
    df.index.name = "timestamp"

    recibido = datetime.now(timezone.utc)

    df.attrs.update({
        "source": "BINANCE",
        "data_type": origen,
        "symbol": simbolo,
        "timeframe": temporalidad,
        "received_at": recibido.isoformat(),
        "is_closed": True,
        "is_synthetic": False,
        "validated": True,
    })

    logger.debug(
        "OHLCV validado: símbolo={}, temporalidad={}, velas={}, origen={}",
        simbolo,
        temporalidad,
        len(df),
        origen,
    )

    return df
