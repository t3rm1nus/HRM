import React from 'react';
import { BadgeModo } from '../../componentes/ui/badgeModo';
import { InsigniaOrigen } from '../../componentes/ui/insigniaOrigen';
import { TarjetaKpi } from '../../componentes/ui/tarjetaKpi';
import { useModoStore } from '../../estado/storeModo';

// Datos simulados para KPIs
const KPIS_SIMULADOS = {
  navTotal: 12547.89,
  pnlTotalDiario: 285.5,
  drawdownActual: -12.5,
  drawdownMaximo: -45.8,
  winRate: 67.5,
  cicloActual: 12,
};
const VARIACION_DIARIA_SIMULADA = 2.3;
const VARIACION_DRAWDOWN_SIMULADA = 31.3;
const WIN_RATE_OBJETIVO = 65;

const calcularVariacionDrawdown = (drawdownActual: number, drawdownMaximo: number): number =>
  drawdownActual - drawdownMaximo < 0 ? VARIACION_DRAWDOWN_SIMULADA : -VARIACION_DRAWDOWN_SIMULADA;

const KpisDeCapital: React.FC = () => (
  <div className="grid grid-cols-2 gap-4 mb-6">
    <TarjetaKpi titulo="NAV Total" valor={KPIS_SIMULADOS.navTotal} variacion={VARIACION_DIARIA_SIMULADA} tendencia="alza" unidad="USD" icono="💰" />
    <TarjetaKpi titulo="PnL Diario" valor={KPIS_SIMULADOS.pnlTotalDiario} variacion={VARIACION_DIARIA_SIMULADA} tendencia="alza" unidad="USD" icono="📈" />
    <TarjetaKpi
      titulo="Drawdown Actual"
      valor={KPIS_SIMULADOS.drawdownActual}
      variacion={calcularVariacionDrawdown(KPIS_SIMULADOS.drawdownActual, KPIS_SIMULADOS.drawdownMaximo)}
      tendencia="baja"
      unidad="%"
      icono="📉"
    />
    <TarjetaKpi titulo="Drawdown Máx." valor={KPIS_SIMULADOS.drawdownMaximo} variacion={0} tendencia="baja" unidad="%" icono="📉" />
  </div>
);

const KpisDeActividad: React.FC = () => (
  <div className="grid grid-cols-2 gap-4">
    <TarjetaKpi
      titulo="Win Rate"
      valor={KPIS_SIMULADOS.winRate}
      variacion={KPIS_SIMULADOS.winRate - WIN_RATE_OBJETIVO}
      tendencia="alza"
      unidad="%"
      icono="✅"
    />
    <TarjetaKpi titulo="Ciclo Actual" valor={KPIS_SIMULADOS.cicloActual} variacion={1} tendencia="alza" unidad="#" icono="🔄" />
  </div>
);

type ModoActual = ReturnType<typeof useModoStore.getState>['modo'];

const InsigniasDeModoYOrigen: React.FC<{ modo: ModoActual }> = ({ modo }) => (
  <div className="mt-4 flex items-center gap-3">
    <BadgeModo modo={modo === 'papel' ? 'paper' : modo} />
    <InsigniaOrigen tipo="sintetico" origen="API" antiguedad="2h" descripcion="Datos de mercado" />
    <InsigniaOrigen tipo="respaldo" origen="Base datos" antiguedad="1d" descripcion="Historial trade" />
  </div>
);

export const KPIsPrincipales: React.FC = () => {
  const modoActual = useModoStore((estado) => estado.modo);

  return (
    <div className="bg-white rounded-xl p-6 shadow-sm">
      <h2 className="text-lg font-medium text-gray-600 mb-6">KPIs Principales</h2>
      <KpisDeCapital />
      <KpisDeActividad />
      <InsigniasDeModoYOrigen modo={modoActual} />
    </div>
  );
};

export default KPIsPrincipales;
