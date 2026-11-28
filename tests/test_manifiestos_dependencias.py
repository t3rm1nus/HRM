"""Pruebas de regresión para las rutas de los manifiestos pip."""

from pathlib import Path


RAIZ_PROYECTO = Path(__file__).resolve().parents[1]
MANIFIESTOS = (
    "requirements.txt",
    "requirements/opcional.txt",
    "requirements/desarrollo.txt",
    "l1_operational/requirements.txt",
    "l2_tactic/requirements.txt",
    "l2_tactic/requeriments.txt",
)


def _rutas_incluidas(ruta_manifiesto: Path) -> list[Path]:
    """Devuelve los archivos incluidos mediante opciones -r."""
    rutas = []
    for linea in ruta_manifiesto.read_text(encoding="utf-8-sig").splitlines():
        linea = linea.strip()
        if not linea or linea.startswith("#"):
            continue
        if linea.startswith("-r "):
            referencia = linea[3:].strip().strip('"').strip("'")
            rutas.append((ruta_manifiesto.parent / referencia).resolve())
    return rutas


def test_todos_los_manifiestos_existen_y_sus_inclusiones_resuelven():
    """Evita referencias -r rotas en los manifiestos mantenidos."""
    for nombre in MANIFIESTOS:
        manifiesto = RAIZ_PROYECTO / nombre
        assert manifiesto.is_file(), f"No existe el manifiesto: {nombre}"
        for incluida in _rutas_incluidas(manifiesto):
            assert incluida.is_file(), (
                f"{nombre} incluye un archivo inexistente: "
                f"{incluida.relative_to(RAIZ_PROYECTO)}"
            )


def test_manifiesto_raiz_no_apunta_a_un_lock_inexistente():
    """El manifiesto raíz no debe anunciar un lock que no existe."""
    contenido = (RAIZ_PROYECTO / "requirements.txt").read_text(encoding="utf-8-sig")
    assert "requirements-lock.txt" not in contenido


def test_instruccion_de_opcionales_usa_la_ruta_real():
    """La instrucción de instalación debe coincidir con la ubicación real."""
    contenido = (RAIZ_PROYECTO / "requirements/opcional.txt").read_text(
        encoding="utf-8-sig"
    )
    assert "pip install -r requirements.txt -r requirements/opcional.txt" in contenido
