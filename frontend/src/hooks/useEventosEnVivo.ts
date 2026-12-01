import { useCallback, useEffect, useRef, useState } from 'react';

export interface EventoEnVivo {
  tipo: string;
  datos: unknown;
  timestamp: string;
}

export interface WebSocketConfig {
  url: string;
  heartbeatInterval?: number;
  maxReconnects?: number;
  onConnect?: () => void;
  onDisconnect?: (motivo: string) => void;
  onEvent?: (evento: EventoEnVivo) => void;
  onReconnect?: (intentos: number) => void;
  validateEvent?: (datos: unknown) => boolean;
}

type EstadoConexion = 'conectando' | 'conectado' | 'desconectado';

export const obtenerURLWS = (): string => {
  if (import.meta.env.VITE_USAR_MOCKS === 'true') return 'ws://localhost:3001';
  const protocolo = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${protocolo}//${window.location.hostname}:8000/ws`;
};

const MAXIMO_RECONEXIONES_PREDETERMINADO = 5;
const ESPERA_BASE_RECONEXION_MS = 1000;
const ESPERA_MAXIMA_RECONEXION_MS = 30_000;
const CODIGO_CIERRE_NORMAL = 1000;
const CODIGO_CIERRE_RECONEXION = 4000;
const TIPO_EVENTO_GENERICO = 'generico';

const calcularEsperaReconexion = (intento: number, base: number, maximo: number): number =>
  Math.min(base * 2 ** Math.max(0, intento - 1), maximo);

interface SesionConexion {
  desmontado: boolean;
  temporizador: ReturnType<typeof setTimeout> | null;
  socket: WebSocket | null;
  intentos: number;
}

interface ContextoConexion {
  configuracionRef: { current: WebSocketConfig };
  socketRef: { current: WebSocket | null };
  fijarEstado: (estado: EstadoConexion) => void;
  fijarIntentos: (intentos: number) => void;
}

const convertirDatosEnEvento = (datos: unknown): EventoEnVivo => {
  const contenido = typeof datos === 'object' && datos !== null ? (datos as Record<string, unknown>) : {};
  return {
    tipo: typeof contenido.tipo === 'string' ? contenido.tipo : TIPO_EVENTO_GENERICO,
    datos: contenido.datos ?? datos,
    timestamp: new Date().toISOString(),
  };
};

const procesarMensajeRecibido = (mensaje: MessageEvent, configuracion: WebSocketConfig): void => {
  try {
    const datos: unknown = JSON.parse(String(mensaje.data));
    if (configuracion.validateEvent && !configuracion.validateEvent(datos)) return;
    configuracion.onEvent?.(convertirDatosEnEvento(datos));
  } catch {
    configuracion.onDisconnect?.('Se recibió un mensaje WebSocket no válido');
  }
};

const manejarApertura = (sesion: SesionConexion, contexto: ContextoConexion): void => {
  if (sesion.desmontado) return sesion.socket?.close();
  sesion.intentos = 0;
  contexto.fijarIntentos(0);
  contexto.fijarEstado('conectado');
  contexto.configuracionRef.current.onConnect?.();
};

const manejarError = (sesion: SesionConexion): void => {
  if (sesion.socket?.readyState === WebSocket.CONNECTING) sesion.socket.close();
};

const programarReconexion = (sesion: SesionConexion, contexto: ContextoConexion): void => {
  const configuracion = contexto.configuracionRef.current;
  sesion.intentos += 1;
  contexto.fijarIntentos(sesion.intentos);
  contexto.fijarEstado('conectando');
  configuracion.onReconnect?.(sesion.intentos);

  const esperaBase = configuracion.heartbeatInterval ?? ESPERA_BASE_RECONEXION_MS;
  sesion.temporizador = setTimeout(
    () => abrirConexion(sesion, contexto),
    calcularEsperaReconexion(sesion.intentos, esperaBase, ESPERA_MAXIMA_RECONEXION_MS),
  );
};

const manejarCierre = (sesion: SesionConexion, contexto: ContextoConexion, socketCerrado: WebSocket): void => {
  if (contexto.socketRef.current === socketCerrado) contexto.socketRef.current = null;
  if (sesion.desmontado) return;

  const configuracion = contexto.configuracionRef.current;
  const maximo = configuracion.maxReconnects ?? MAXIMO_RECONEXIONES_PREDETERMINADO;
  if (sesion.intentos >= maximo) {
    contexto.fijarEstado('desconectado');
    configuracion.onDisconnect?.('Máximo de reconexiones alcanzado');
    return;
  }
  programarReconexion(sesion, contexto);
};

function abrirConexion(sesion: SesionConexion, contexto: ContextoConexion): void {
  if (sesion.desmontado) return;
  contexto.fijarEstado('conectando');

  try {
    const socket = new WebSocket(contexto.configuracionRef.current.url);
    sesion.socket = socket;
    contexto.socketRef.current = socket;
    socket.onopen = () => manejarApertura(sesion, contexto);
    socket.onmessage = (mensaje) => procesarMensajeRecibido(mensaje, contexto.configuracionRef.current);
    socket.onerror = () => manejarError(sesion);
    socket.onclose = () => manejarCierre(sesion, contexto, socket);
  } catch (error) {
    contexto.fijarEstado('desconectado');
    contexto.configuracionRef.current.onDisconnect?.(
      error instanceof Error ? error.message : 'No se pudo abrir WebSocket',
    );
  }
}

const cerrarSesion = (sesion: SesionConexion, contexto: ContextoConexion): void => {
  sesion.desmontado = true;
  if (sesion.temporizador) clearTimeout(sesion.temporizador);
  sesion.socket?.close(CODIGO_CIERRE_NORMAL, 'Componente desmontado');
  contexto.socketRef.current = null;
};

const iniciarConexionReconectable = (contexto: ContextoConexion): (() => void) => {
  const sesion: SesionConexion = { desmontado: false, temporizador: null, socket: null, intentos: 0 };
  abrirConexion(sesion, contexto);
  return () => cerrarSesion(sesion, contexto);
};

export const useEventosEnVivo = (configuracion: WebSocketConfig) => {
  const [estado, setEstado] = useState<EstadoConexion>('desconectado');
  const [intentosReconexion, setIntentosReconexion] = useState(0);
  const [versionConexion, setVersionConexion] = useState(0);
  const socketRef = useRef<WebSocket | null>(null);
  const configuracionRef = useRef(configuracion);
  configuracionRef.current = configuracion;

  useEffect(
    () =>
      iniciarConexionReconectable({
        configuracionRef,
        socketRef,
        fijarEstado: setEstado,
        fijarIntentos: setIntentosReconexion,
      }),
    [configuracion.url, configuracion.maxReconnects, configuracion.heartbeatInterval, versionConexion],
  );

  const enviar = useCallback((datos: unknown): boolean => {
    const socket = socketRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN) return false;
    socket.send(JSON.stringify(datos));
    return true;
  }, []);

  const forzarReconexion = useCallback(() => {
    socketRef.current?.close(CODIGO_CIERRE_RECONEXION, 'Reconexión solicitada');
    setVersionConexion((version) => version + 1);
  }, []);

  const cerrarConexion = useCallback(() => {
    socketRef.current?.close(CODIGO_CIERRE_NORMAL, 'Cierre solicitado');
    socketRef.current = null;
    setEstado('desconectado');
  }, []);

  return {
    estado,
    enviar,
    forzarReconexion,
    intentosReconexion,
    onDisconnect: cerrarConexion,
  };
};
