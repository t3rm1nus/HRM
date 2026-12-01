import React from 'react';
import { useModoStore } from '../estado/storeModo';
import { BadgeModo } from './ui/badgeModo';
import { ControlModoSesion } from './ControlModoSesion';
import { ModalConfirmacionFuerte } from './modaConfirmacionFuerte';
import { ModoAplicacion, PALABRAS_VERIFICACION } from '../dominio/modo';

type EstadoConexionNavbar = ReturnType<typeof useModoStore.getState>['estadoConexion'];

interface PresentacionConexion {
  texto: string;
  colorTexto: string;
  colorPunto: string;
}

const PRESENTACION_CONECTADO: PresentacionConexion = { texto: 'Conectado', colorTexto: 'text-green-600', colorPunto: 'bg-green-500' };
const PRESENTACION_DESCONECTADO: PresentacionConexion = { texto: 'Desconectado', colorTexto: 'text-red-600', colorPunto: 'bg-red-500' };
const PRESENTACION_PENDIENTE: PresentacionConexion = { texto: 'Pendiente', colorTexto: 'text-amber-600', colorPunto: 'bg-amber-500' };

const obtenerPresentacionConexion = (estado: EstadoConexionNavbar): PresentacionConexion => {
  if (estado === 'conectado') return PRESENTACION_CONECTADO;
  if (estado === 'desconectado') return PRESENTACION_DESCONECTADO;
  return PRESENTACION_PENDIENTE;
};

const IndicadorModo: React.FC<{ modo: ModoAplicacion; confirmado: boolean }> = ({ modo, confirmado }) =>
  confirmado ? (
    <BadgeModo modo={modo === ModoAplicacion.PAPERA ? 'paper' : modo} />
  ) : (
    <span
      className="px-3 py-2 rounded-lg text-sm font-semibold bg-gray-200 text-gray-600"
      title="El backend no ha confirmado el modo de operación"
    >
      MODO SIN CONFIRMAR
    </span>
  );

const IndicadorConexion: React.FC<{ estado: EstadoConexionNavbar; latenciaMs: number }> = ({ estado, latenciaMs }) => {
  const presentacion = obtenerPresentacionConexion(estado);
  return (
    <div className="flex items-center gap-4 text-sm text-gray-600">
      <span className={`flex items-center gap-1.5 ${presentacion.colorTexto}`}>
        <span className={`w-2 h-2 rounded-full ${presentacion.colorPunto}`} />
        {presentacion.texto}
      </span>
      {latenciaMs >= 0 && <span className="flex items-center gap-1.5">⏱️{latenciaMs}ms</span>}
    </div>
  );
};

interface AccionesEmergenciaProps {
  cicloCount: number;
  alarmeActivado: boolean;
  deteniendo: boolean;
  alDetener: () => void;
}

const AccionesEmergencia: React.FC<AccionesEmergenciaProps> = ({ cicloCount, alarmeActivado, deteniendo, alDetener }) => (
  <div className="flex items-center gap-3">
    <div className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-gray-50">
      📊
      <span className="text-sm font-semibold">Ciclo {cicloCount}</span>
    </div>
    <div
      className={`flex items-center justify-center w-3 h-3 rounded-full ${alarmeActivado ? 'bg-red-500' : 'bg-gray-300'}`}
      title={alarmeActivado ? 'Alarme activado' : 'Sin alarme'}
    />
    <button
      type="button"
      className="flex items-center gap-2 px-3 py-2 rounded-lg text-sm font-medium bg-gray-200 text-gray-500 cursor-not-allowed"
      onClick={alDetener}
      disabled
      title="No disponible: el backend aún no expone un endpoint de parada"
    >
      🛑
      <span className="hidden sm:inline">{deteniendo ? 'Detenido' : 'Detener'}</span>
    </button>
  </div>
);

interface ModalesEmergenciaProps {
  confirmacionActiva: boolean;
  detencionConfirmada: boolean;
  alConfirmar: () => void;
  alCancelar: () => void;
}

const ModalesEmergencia: React.FC<ModalesEmergenciaProps> = ({ confirmacionActiva, detencionConfirmada, alConfirmar, alCancelar }) => (
  <>
    <ModalConfirmacionFuerte
      activo={confirmacionActiva}
      verificando={false}
      titulo="Confirmar emergencia"
      textoPrimario="La operación se detendrá inmediatamente. Escribe CONFIRMAR para continuar."
      palabraEsperada={PALABRAS_VERIFICACION.CONFIRMAR}
      onConfirmar={alConfirmar}
      onCancelar={alCancelar}
    />
    <ModalConfirmacionFuerte
      activo={detencionConfirmada}
      verificando={true}
      titulo="¿Seguro que deseas detener todo?"
      textoPrimario="Esta acción es irreversible. Escribe CONFIRMAR para confirmar la detención de emergencia."
      palabraEsperada={PALABRAS_VERIFICACION.CONFIRMAR}
      onConfirmar={alConfirmar}
      onCancelar={alCancelar}
    />
  </>
);

export const Navbar: React.FC = () => {
  const {
    modo,
    estadoConexion,
    latenciaMs,
    deteniendo,
    alarmeActivado,
    cicloCount,
    modoConfirmado,
    confirmarDetencionEmergencia,
    cancelarDetencionEmergencia,
  } = useModoStore();

  const [confirmacionActiva, setConfirmacionActiva] = React.useState(false);
  const [detenerConfirmado, setDetenerConfirmado] = React.useState(false);

  const cerrarModales = (): void => {
    setConfirmacionActiva(false);
    setDetenerConfirmado(false);
  };

  const solicitarEmergencia = (): void => {
    if (deteniendo) return setDetenerConfirmado(true);
    setConfirmacionActiva(true);
  };

  const confirmarEmergencia = (): void => {
    cerrarModales();
    confirmarDetencionEmergencia();
  };

  const cancelarEmergencia = (): void => {
    cerrarModales();
    cancelarDetencionEmergencia();
  };

  return (
    <>
      <header className="bg-white border-b border-gray-200 sticky top-0 z-40">
        <div className="flex items-center justify-between px-4 py-3">
          <div className="flex items-center gap-4">
            <IndicadorModo modo={modo} confirmado={modoConfirmado} />
            <ControlModoSesion />
            <IndicadorConexion estado={estadoConexion} latenciaMs={latenciaMs} />
          </div>
          <AccionesEmergencia
            cicloCount={cicloCount}
            alarmeActivado={alarmeActivado}
            deteniendo={deteniendo}
            alDetener={solicitarEmergencia}
          />
        </div>
      </header>
      <ModalesEmergencia
        confirmacionActiva={confirmacionActiva}
        detencionConfirmada={detenerConfirmado}
        alConfirmar={confirmarEmergencia}
        alCancelar={cancelarEmergencia}
      />
    </>
  );
};
