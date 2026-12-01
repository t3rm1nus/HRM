import React from 'react';

interface Informe {
  id: string;
  fecha: string;
  simbolo: string;
  perfil: string;
  retorno: number;
  drawdown: number;
}

interface FormularioBacktest {
  inicio: string;
  fin: string;
  simbolo: string;
  perfil: string;
}

const INFORMES: Informe[] = [
  { id: 'B1', fecha: '2026-02-10', simbolo: 'BTCUSDT', perfil: 'conservador', retorno: 0.12, drawdown: -0.05 },
  { id: 'B2', fecha: '2026-02-11', simbolo: 'ETHUSDT', perfil: 'agresivo', retorno: 0.08, drawdown: -0.08 },
];

const FORMULARIO_INICIAL: FormularioBacktest = { inicio: '', fin: '', simbolo: '', perfil: 'conservador' };
const PROGRESO_COMPLETO = 100;
const INCREMENTO_PROGRESO = 20;
const INTERVALO_PROGRESO_MS = 300;
const MAXIMO_INFORMES_COMPARABLES = 2;
const ESTILO_CAMPO = 'px-3 py-2 border rounded-lg text-sm';
const ESTILO_DIFERENCIA = 'text-blue-600 font-semibold';

const formularioEstaCompleto = (formulario: FormularioBacktest): boolean =>
  Boolean(formulario.inicio && formulario.fin && formulario.simbolo);

const calcularSiguienteProgreso = (progreso: number): number =>
  Math.min(PROGRESO_COMPLETO, progreso + INCREMENTO_PROGRESO);

const alternarSeleccion = (seleccion: string[], id: string, marcado: boolean): string[] =>
  marcado ? [...seleccion, id].slice(-MAXIMO_INFORMES_COMPARABLES) : seleccion.filter((elegido) => elegido !== id);

const claseSiDifieren = (valorA: number, valorB: number): string => (valorA !== valorB ? ESTILO_DIFERENCIA : '');

const useProgresoBacktest = () => {
  const [progreso, setProgreso] = React.useState(0);
  const [ejecutando, setEjecutando] = React.useState(false);
  const temporizadorRef = React.useRef<ReturnType<typeof setInterval> | null>(null);

  const detenerTemporizador = (): void => {
    if (temporizadorRef.current) clearInterval(temporizadorRef.current);
    temporizadorRef.current = null;
  };

  React.useEffect(() => detenerTemporizador, []);

  React.useEffect(() => {
    if (progreso < PROGRESO_COMPLETO) return;
    detenerTemporizador();
    setEjecutando(false);
  }, [progreso]);

  const iniciar = (): void => {
    detenerTemporizador();
    setEjecutando(true);
    setProgreso(0);
    temporizadorRef.current = setInterval(() => setProgreso(calcularSiguienteProgreso), INTERVALO_PROGRESO_MS);
  };

  return { progreso, ejecutando, iniciar };
};

interface PanelLanzamientoProps {
  formulario: FormularioBacktest;
  alCambiar: (formulario: FormularioBacktest) => void;
  ejecutando: boolean;
  progreso: number;
  alLanzar: () => void;
}

const PanelLanzamiento: React.FC<PanelLanzamientoProps> = ({ formulario, alCambiar, ejecutando, progreso, alLanzar }) => (
  <div className="mt-6 bg-white border rounded-xl p-4">
    <h2 className="font-semibold mb-2">Lanzar backtest</h2>
    <div className="grid grid-cols-1 sm:grid-cols-4 gap-2">
      <input type="date" value={formulario.inicio} onChange={(e) => alCambiar({ ...formulario, inicio: e.target.value })} className={ESTILO_CAMPO} />
      <input type="date" value={formulario.fin} onChange={(e) => alCambiar({ ...formulario, fin: e.target.value })} className={ESTILO_CAMPO} />
      <input placeholder="Símbolo" value={formulario.simbolo} onChange={(e) => alCambiar({ ...formulario, simbolo: e.target.value })} className={ESTILO_CAMPO} />
      <select value={formulario.perfil} onChange={(e) => alCambiar({ ...formulario, perfil: e.target.value })} className={ESTILO_CAMPO}>
        <option value="conservador">conservador</option>
        <option value="agresivo">agresivo</option>
      </select>
    </div>
    <button type="button" onClick={alLanzar} disabled={ejecutando} className="mt-3 px-4 py-2 bg-blue-600 text-white rounded-lg disabled:opacity-50">
      Lanzar
    </button>
    {ejecutando && (
      <div className="mt-3">
        <div className="h-2 bg-gray-200 rounded">
          <div className="h-2 bg-blue-500 rounded" style={{ width: `${progreso}%` }} />
        </div>
        <p className="text-xs mt-1">{progreso}%</p>
      </div>
    )}
  </div>
);

interface ListaInformesProps {
  seleccion: string[];
  alCambiarSeleccion: (seleccion: string[]) => void;
}

const ListaInformes: React.FC<ListaInformesProps> = ({ seleccion, alCambiarSeleccion }) => (
  <div className="mt-6 bg-white border rounded-xl p-4">
    <h2 className="font-semibold mb-2">Informes previos</h2>
    <ul className="text-sm space-y-1">
      {INFORMES.map((informe) => (
        <li key={informe.id} className="flex items-center gap-2">
          <input
            type="checkbox"
            checked={seleccion.includes(informe.id)}
            onChange={(e) => alCambiarSeleccion(alternarSeleccion(seleccion, informe.id, e.target.checked))}
          />
          {informe.id} - {informe.simbolo} - {informe.perfil} (ret {informe.retorno}, dd {informe.drawdown})
        </li>
      ))}
    </ul>
  </div>
);

const FilaComparacion: React.FC<{ metrica: string; valorA: number; valorB: number }> = ({ metrica, valorA, valorB }) => (
  <tr>
    <td>{metrica}</td>
    <td className={claseSiDifieren(valorA, valorB)}>{valorA}</td>
    <td className={claseSiDifieren(valorA, valorB)}>{valorB}</td>
  </tr>
);

const TablaComparacion: React.FC<{ a: Informe; b: Informe }> = ({ a, b }) => (
  <div className="mt-6 bg-white border rounded-xl p-4">
    <h2 className="font-semibold mb-2">Comparación</h2>
    <table className="min-w-full text-sm">
      <thead>
        <tr>
          <th className="text-left">Métrica</th>
          <th className="text-left">{a.id}</th>
          <th className="text-left">{b.id}</th>
        </tr>
      </thead>
      <tbody>
        <FilaComparacion metrica="Retorno" valorA={a.retorno} valorB={b.retorno} />
        <FilaComparacion metrica="Drawdown" valorA={a.drawdown} valorB={b.drawdown} />
      </tbody>
    </table>
  </div>
);

const buscarInforme = (id: string | undefined): Informe | undefined => INFORMES.find((informe) => informe.id === id);

export const PaginaBacktesting: React.FC = () => {
  const [formulario, setFormulario] = React.useState<FormularioBacktest>(FORMULARIO_INICIAL);
  const [seleccion, setSeleccion] = React.useState<string[]>([]);
  const { progreso, ejecutando, iniciar } = useProgresoBacktest();

  const lanzar = (): void => {
    if (formularioEstaCompleto(formulario)) iniciar();
  };

  const informeA = buscarInforme(seleccion[0]);
  const informeB = buscarInforme(seleccion[1]);

  return (
    <div className="max-w-7xl mx-auto px-4 py-8">
      <h1 className="text-2xl font-bold text-gray-900">Backtesting</h1>
      <div className="mt-4 bg-amber-50 border border-amber-200 rounded-xl p-3 text-sm text-amber-800">
        Aviso: posibles sesgos de look-ahead, fuga de datos y costes no modelados.
      </div>
      <PanelLanzamiento formulario={formulario} alCambiar={setFormulario} ejecutando={ejecutando} progreso={progreso} alLanzar={lanzar} />
      <ListaInformes seleccion={seleccion} alCambiarSeleccion={setSeleccion} />
      <div className="mt-6 bg-white border rounded-xl p-4">
        <h2 className="font-semibold mb-2">Visor (equity / drawdown / distribución)</h2>
        <p className="text-sm text-gray-600">Gráficos simulados</p>
      </div>
      {informeA && informeB && <TablaComparacion a={informeA} b={informeB} />}
    </div>
  );
};
