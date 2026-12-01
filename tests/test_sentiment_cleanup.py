import asyncio
import gc
from unittest.mock import Mock

import pytest

from l3_strategy import sentiment_inference


def test_limpieza_no_necesita_event_loop(monkeypatch):
    """
    La limpieza debe funcionar aunque no exista un event loop.
    """
    obtener_event_loop = Mock(
        side_effect=RuntimeError("There is no current event loop")
    )
    recolectar_basura = Mock(return_value=0)

    monkeypatch.setattr(
        asyncio,
        "get_event_loop",
        obtener_event_loop,
    )
    monkeypatch.setattr(
        gc,
        "collect",
        recolectar_basura,
    )

    sentiment_inference.cleanup_http_resources()

    obtener_event_loop.assert_not_called()
    recolectar_basura.assert_called_once()


def test_limpieza_no_depende_del_logger(monkeypatch):
    """
    La limpieza no debe utilizar loggers que podrían estar cerrados.
    """
    registrar_advertencia = Mock(
        side_effect=UnicodeEncodeError(
            "cp1252",
            "⚠",
            0,
            1,
            "carácter no representable",
        )
    )
    recolectar_basura = Mock(return_value=0)

    monkeypatch.setattr(
        sentiment_inference.logger,
        "warning",
        registrar_advertencia,
    )
    monkeypatch.setattr(
        gc,
        "collect",
        recolectar_basura,
    )

    sentiment_inference.cleanup_http_resources()

    registrar_advertencia.assert_not_called()
    recolectar_basura.assert_called_once()


def test_limpieza_no_inspecciona_ni_cancela_tareas(monkeypatch):
    """
    La limpieza de salida no debe manipular tareas asyncio.
    """
    inspeccionar_tareas = Mock(
        side_effect=AssertionError(
            "No se deben inspeccionar tareas durante atexit"
        )
    )
    recolectar_basura = Mock(return_value=0)

    monkeypatch.setattr(
        asyncio,
        "all_tasks",
        inspeccionar_tareas,
    )
    monkeypatch.setattr(
        gc,
        "collect",
        recolectar_basura,
    )

    sentiment_inference.cleanup_http_resources()

    inspeccionar_tareas.assert_not_called()
    recolectar_basura.assert_called_once()


def test_limpieza_no_interrumpe_el_cierre_si_falla_gc(monkeypatch):
    """
    Un error de garbage collection no debe interrumpir el apagado.
    """
    recolectar_basura = Mock(
        side_effect=RuntimeError("Error durante gc.collect")
    )

    monkeypatch.setattr(
        gc,
        "collect",
        recolectar_basura,
    )

    sentiment_inference.cleanup_http_resources()

    recolectar_basura.assert_called_once()