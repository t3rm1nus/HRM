"""Exclusión entre procesos del runtime (Fase 2)."""
import subprocess
import sys
import textwrap

from system.bloqueo_proceso_runtime import BloqueoProcesoRuntime, obtener_ruta_bloqueo


def test_segundo_bloqueo_en_el_mismo_proceso_es_rechazado(tmp_path):
    ruta = tmp_path / "r.lock"
    primero, segundo = BloqueoProcesoRuntime(ruta), BloqueoProcesoRuntime(ruta)
    assert primero.adquirir() is True
    assert segundo.adquirir() is False
    primero.liberar()
    assert segundo.adquirir() is True
    segundo.liberar()


def test_liberar_es_idempotente(tmp_path):
    bloqueo = BloqueoProcesoRuntime(tmp_path / "r.lock")
    bloqueo.adquirir(); bloqueo.liberar(); bloqueo.liberar()
    assert not bloqueo.adquirido


def test_proceso_externo_no_puede_adquirir_y_si_tras_su_muerte(tmp_path):
    ruta = tmp_path / "r.lock"
    codigo = textwrap.dedent(f"""
        import sys; sys.path.insert(0, {str(__import__('os').getcwd())!r})
        from pathlib import Path
        from system.bloqueo_proceso_runtime import BloqueoProcesoRuntime
        sys.exit(0 if BloqueoProcesoRuntime(Path({str(ruta)!r})).adquirir() else 3)
    """)
    propio = BloqueoProcesoRuntime(ruta)
    assert propio.adquirir()
    assert subprocess.run([sys.executable, "-c", codigo], capture_output=True).returncode == 3
    propio.liberar()
    assert subprocess.run([sys.executable, "-c", codigo], capture_output=True).returncode == 0
    assert BloqueoProcesoRuntime(ruta).adquirir(), "un proceso muerto no deja cerrojo huérfano"


def test_ruta_configurable_por_entorno(monkeypatch, tmp_path):
    monkeypatch.setenv("HRM_LOCK_PATH", str(tmp_path / "x.lock"))
    assert obtener_ruta_bloqueo() == tmp_path / "x.lock"
