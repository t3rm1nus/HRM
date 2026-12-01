import React, { useState, useCallback } from 'react';
import { BOTON_CONFIRMAR, BOTON_CANCELAR, BOTON_CERRAR } from '../constantes/boton';

interface ModalConfirmacionFuerteProps {
  titulo: string;
  textoPrimario: string;
  palabraEsperada: string;
  onConfirmar: () => void;
  onCancelar: () => void;
  activo: boolean;
  verificando: boolean;
}

const MENSAJE_PALABRA_INCORRECTA = 'Palabra incorrecta. Intenta de nuevo.';

const coincideConPalabraEsperada = (escrito: string, palabraEsperada: string): boolean =>
  escrito.toUpperCase() === palabraEsperada;

interface CabeceraModalProps {
  titulo: string;
  deshabilitado: boolean;
  alCerrar: () => void;
}

const CabeceraModal: React.FC<CabeceraModalProps> = ({ titulo, deshabilitado, alCerrar }) => (
  <div className="mb-4 flex items-center justify-between">
    <h3 className="text-lg font-bold text-red-700">{titulo}</h3>
    <button type="button" className="rounded-lg p-1 hover:bg-gray-100" onClick={alCerrar} disabled={deshabilitado}>
      {BOTON_CERRAR}
    </button>
  </div>
);

interface CampoPalabraProps {
  valor: string;
  error: string;
  deshabilitado: boolean;
  alCambiar: (valor: string) => void;
}

const CampoPalabra: React.FC<CampoPalabraProps> = ({ valor, error, deshabilitado, alCambiar }) => (
  <div className="mb-4">
    <label htmlFor="palabra" className="mb-1 block text-xs font-medium text-gray-500">
      Escribe la palabra de seguridad
    </label>
    <input
      id="palabra"
      type="text"
      autoComplete="off"
      value={valor}
      onChange={(evento) => alCambiar(evento.target.value)}
      className="w-full rounded-lg border border-gray-300 px-3 py-2 text-sm focus:border-red-500 focus:outline-none focus:ring-2 focus:ring-red-200"
      placeholder="Escribe la palabra exacta..."
      disabled={deshabilitado}
    />
    {error && <p className="mt-1 text-xs text-red-600">{error}</p>}
  </div>
);

interface BotonesModalProps {
  verificando: boolean;
  confirmacionBloqueada: boolean;
  alCancelar: () => void;
  alConfirmar: () => void;
}

const BotonesModal: React.FC<BotonesModalProps> = ({ verificando, confirmacionBloqueada, alCancelar, alConfirmar }) => (
  <div className="flex gap-3">
    <button
      type="button"
      className="flex-1 rounded-lg border border-gray-300 px-4 py-2 text-sm font-medium text-gray-700 hover:bg-gray-50 disabled:opacity-50"
      onClick={alCancelar}
      disabled={verificando}
    >
      {BOTON_CANCELAR}
    </button>
    <button
      type="button"
      className="flex-1 rounded-lg bg-red-600 px-4 py-2 text-sm font-medium text-white hover:bg-red-700 disabled:opacity-50"
      onClick={alConfirmar}
      disabled={verificando || confirmacionBloqueada}
    >
      {verificando ? 'Verificando...' : BOTON_CONFIRMAR}
    </button>
  </div>
);

export const ModalConfirmacionFuerte: React.FC<ModalConfirmacionFuerteProps> = ({
  titulo,
  textoPrimario,
  palabraEsperada,
  onConfirmar,
  onCancelar,
  activo,
  verificando,
}) => {
  const [escrito, setEscrito] = useState('');
  const [error, setError] = useState('');

  const verificar = useCallback(() => {
    if (!coincideConPalabraEsperada(escrito, palabraEsperada)) {
      setError(MENSAJE_PALABRA_INCORRECTA);
      return;
    }
    setError('');
    onConfirmar();
  }, [escrito, palabraEsperada, onConfirmar]);

  const actualizarEscrito = (valor: string): void => {
    setEscrito(valor);
    setError('');
  };

  if (!activo) return null;

  return (
    <div className="fixed inset-0 z-[9999] flex items-center justify-center bg-black/60 p-4" role="dialog" aria-modal="true">
      <div className="w-full max-w-md rounded-2xl bg-white p-6 shadow-2xl">
        <CabeceraModal titulo={titulo} deshabilitado={verificando} alCerrar={onCancelar} />
        <p className="mb-4 text-sm text-gray-600">{textoPrimario}</p>
        <CampoPalabra valor={escrito} error={error} deshabilitado={verificando} alCambiar={actualizarEscrito} />
        <BotonesModal
          verificando={verificando}
          confirmacionBloqueada={!coincideConPalabraEsperada(escrito, palabraEsperada)}
          alCancelar={onCancelar}
          alConfirmar={verificar}
        />
      </div>
    </div>
  );
};
