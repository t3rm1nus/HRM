from dataclasses import dataclass

import pytest

from comms.config import HRMAppConfig
from l1_operational.binance_client import BinanceClient


def test_acepta_diccionario_y_sobrescribe_valores_por_defecto():
    configuracion = BinanceClient._cargar_configuracion({"PAPER_MODE": False})

    assert configuracion["PAPER_MODE"] is False


def test_acepta_configuracion_tipada_sin_fallar():
    # Regresión: dict.update(HRMAppConfig) llamaba a __getitem__(0)
    # y lanzaba "hasattr(): attribute name must be string".
    config_tipada = HRMAppConfig(paper_mode=True, use_testnet=True)

    configuracion = BinanceClient._cargar_configuracion(config_tipada)

    assert configuracion["PAPER_MODE"] is True
    assert configuracion["USE_TESTNET"] is True


def test_traduce_credenciales_de_la_configuracion_tipada():
    config_tipada = HRMAppConfig(binance_api_key="clave", binance_api_secret="secreto")

    convertida = BinanceClient._convertir_config_a_diccionario(config_tipada)

    assert convertida["BINANCE_API_KEY"] == "clave"
    assert convertida["BINANCE_API_SECRET"] == "secreto"


def test_configuracion_vacia_devuelve_diccionario_vacio():
    assert BinanceClient._convertir_config_a_diccionario(None) == {}


def test_rechaza_tipos_de_configuracion_no_soportados():
    with pytest.raises(TypeError):
        BinanceClient._convertir_config_a_diccionario(["no", "valido"])
