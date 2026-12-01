import React from 'react';

type Severidad = 'alta' | 'media';

interface Alerta {
  id: string;
  severidad: Severidad;
  mensaje: string;
}

const LIMITES = [
  { nombre: 'Drawdown', uso: 0.9, limite: 1.0 },
  { nombre: 'Exposición', uso: 0.6, limite: 1.0 },
  { nombre: 'Tamaño', uso: 0.4, limite: 1.0 },
  { nombre: 'Reserva USDT', uso: 0.3, limite: 1.0 },
];

const ALERTAS_INICIALES: Alerta[] = [
  { id: '1', severidad: 'alta', mensaje: 'Drawdown supera 85%' },
  { id: '2', severidad: 'media', mensaje: 'Exposición BTC alta' },
];

const UMBRAL_USO_CRITICO = 0.85;
const PORCENTAJE_TOTAL = 100;

const TarjetaSeccion: React.FC<{ titulo: string; children: React.ReactNode }> = ({ titulo, children }) => (
  <div className="mt-6 bg-white border rounded-xl p-4">
    <h2 className="font-semibold mb-2">{titulo}</h2>
    {children}
  </div>
);

const ListaSimple: React.FC<{ elementos: string[] }> = ({ elementos }) => (
  <ul className="text-sm">
    {elementos.map((elemento) => (
      <li key={elemento}>{elemento}</li>
    ))}
  </ul>
);

const TarjetaLimite: React.FC<{ nombre: string; uso: number; limite: number }> = ({ nombre, uso, limite }) => {
  const proporcion = uso / limite;
  const critico = proporcion >= UMBRAL_USO_CRITICO;
  return (
    <div className="bg-white border rounded-xl p-4">
      <p className="text-sm font-semibold">{nombre}</p>
      <div className="mt-2 h-3 bg-gray-200 rounded">
        <div className={`h-3 rounded ${critico ? 'bg-red-500' : 'bg-green-500'}`} style={{ width: `${proporcion * PORCENTAJE_TOTAL}%` }} />
      </div>
      <p className={`text-xs mt-1 ${critico ? 'text-red-600' : 'text-gray-600'}`}>{(proporcion * PORCENTAJE_TOTAL).toFixed(0)}%</p>
    </div>
  );
};

const CuadriculaLimites: React.FC = () => (
  <div className="mt-4 grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-3">
    {LIMITES.map((limite) => (
      <TarjetaLimite key={limite.nombre} {...limite} />
    ))}
  </div>
);

const MetricasDeRiesgo: React.FC = () => (
  <div className="mt-6 grid grid-cols-1 md:grid-cols-2 gap-4">
    <div className="bg-white border rounded-xl p-4">
      <h2 className="font-semibold mb-2">VaR / CVaR</h2>
      <p className="text-sm">VaR 95%: -2.3%</p>
      <p className="text-sm">CVaR 95%: -3.1%</p>
    </div>
    <div className="bg-white border rounded-xl p-4">
      <h2 className="font-semibold mb-2">Matriz de correlación</h2>
      <p className="text-sm text-gray-600">BTC-ETH: 0.72</p>
    </div>
  </div>
);

interface FeedAlertasProps {
  alertas: Alerta[];
  filtro: string;
  alCambiarFiltro: (filtro: string) => void;
  alReconocer: (id: string) => void;
}

const FeedAlertas: React.FC<FeedAlertasProps> = ({ alertas, filtro, alCambiarFiltro, alReconocer }) => (
  <div className="mt-6 bg-white border rounded-xl p-4">
    <div className="flex items-center justify-between mb-2">
      <h2 className="font-semibold">Feed de alertas</h2>
      <select value={filtro} onChange={(evento) => alCambiarFiltro(evento.target.value)} className="px-2 py-1 border rounded text-sm">
        <option value="">Todas</option>
        <option value="alta">Alta</option>
        <option value="media">Media</option>
      </select>
    </div>
    <ul className="text-sm space-y-2">
      {alertas.map((alerta) => (
        <li key={alerta.id} className="flex items-center justify-between">
          <span className={alerta.severidad === 'alta' ? 'text-red-600' : 'text-yellow-600'}>
            [{alerta.severidad}] {alerta.mensaje}
          </span>
          <button type="button" onClick={() => alReconocer(alerta.id)} className="text-xs text-blue-600 hover:underline">
            Reconocer
          </button>
        </li>
      ))}
    </ul>
  </div>
);

const filtrarAlertasPorSeveridad = (alertas: Alerta[], filtro: string): Alerta[] =>
  alertas.filter((alerta) => (filtro ? alerta.severidad === filtro : true));

export const PaginaRiesgo: React.FC = () => {
  const [alertas, setAlertas] = React.useState<Alerta[]>(ALERTAS_INICIALES);
  const [filtro, setFiltro] = React.useState('');

  const reconocerAlerta = (id: string): void => setAlertas((actuales) => actuales.filter((alerta) => alerta.id !== id));

  return (
    <div className="max-w-7xl mx-auto px-4 py-8">
      <h1 className="text-2xl font-bold text-gray-900">Riesgo</h1>
      <CuadriculaLimites />
      <TarjetaSeccion titulo="Stop-loss activos">
        <ListaSimple elementos={['BTCUSDT - SL 2%', 'ETHUSDT - SL 2.5%']} />
      </TarjetaSeccion>
      <TarjetaSeccion titulo="Circuit breakers">
        <ListaSimple elementos={['Drawdown diario: umbral 8%', 'Volatilidad: umbral 5%']} />
      </TarjetaSeccion>
      <MetricasDeRiesgo />
      <TarjetaSeccion titulo="Escenarios de estrés">
        <ListaSimple elementos={['Crash -20%: -4.5%', 'Rally +15%: +3.2%']} />
      </TarjetaSeccion>
      <TarjetaSeccion titulo="Histórico rechazos RiskGuard">
        <ListaSimple elementos={['2026-02-12 - orden excede tamaño']} />
      </TarjetaSeccion>
      <FeedAlertas
        alertas={filtrarAlertasPorSeveridad(alertas, filtro)}
        filtro={filtro}
        alCambiarFiltro={setFiltro}
        alReconocer={reconocerAlerta}
      />
    </div>
  );
};
