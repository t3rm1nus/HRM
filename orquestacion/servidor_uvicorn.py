"""Servidor Uvicorn de HRM: propaga el apagado al runtime sin relanzar la señal."""
import asyncio
import contextlib
from types import FrameType
from typing import Iterator, Optional

import uvicorn

from core.logging import logger


class ServidorUvicornHRM(uvicorn.Server):
    """Propaga la señal SIGINT/SIGTERM de Uvicorn al runtime HRM."""

    def __init__(self, configuracion: uvicorn.Config, evento_apagado: asyncio.Event) -> None:
        super().__init__(configuracion)
        self.evento_apagado = evento_apagado

    def handle_exit(self, sig: int, frame: Optional[FrameType]) -> None:
        super().handle_exit(sig, frame)
        self.evento_apagado.set()

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        """Evita que Uvicorn relance la señal al terminar y rompa el apagado ordenado."""
        try:
            with super().capture_signals():
                yield
        except KeyboardInterrupt:
            logger.info("Señal de interrupción recibida; apagado ordenado en curso")
