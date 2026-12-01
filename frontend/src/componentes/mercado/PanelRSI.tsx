import { useMemo } from 'react';
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { calcularRsi } from '../../dominio/indicadores/calculos';

export interface PanelRSIProps {
  datosCierres: { timestamp: string; cierre: number }[];
  timeframe: string;
  tema?: 'light' | 'dark';
}

const RSI_SOBREVENTA = 30;
const RSI_NEUTRO = 50;
const RSI_SOBRECOMPRA = 70;
const RSI_MINIMO = 0;
const RSI_MAXIMO = 100;

export const PanelRSI = ({ datosCierres, tema = 'dark' }: PanelRSIProps) => {
  const datos = useMemo(() => {
    const rsi = calcularRsi(datosCierres.map((dato) => dato.cierre));
    return datosCierres.map((dato, indice) => ({ timestamp: dato.timestamp, rsi: rsi[indice] }));
  }, [datosCierres]);
  const colorTexto = tema === 'dark' ? '#F9FAFB' : '#111827';
  return (
    <section className="border-t border-gray-200 p-4">
      <h3 className="mb-2 text-xs font-medium" style={{ color: colorTexto }}>RSI (14)</h3>
      <div className="h-[150px] w-full">
        <ResponsiveContainer>
          <LineChart data={datos}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="timestamp" hide />
            <YAxis domain={[RSI_MINIMO, RSI_MAXIMO]} ticks={[RSI_MINIMO, RSI_SOBREVENTA, RSI_NEUTRO, RSI_SOBRECOMPRA, RSI_MAXIMO]} tick={{ fill: colorTexto, fontSize: 10 }} />
            <Tooltip />
            <ReferenceLine y={RSI_SOBRECOMPRA} stroke="#EF4444" strokeDasharray="4 4" />
            <ReferenceLine y={RSI_SOBREVENTA} stroke="#10B981" strokeDasharray="4 4" />
            <Line type="monotone" dataKey="rsi" name="RSI" stroke="#F59E0B" dot={false} connectNulls isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="text-xs text-gray-500">Sobrecompra: 70 | Sobreventa: 30</p>
    </section>
  );
};

export default PanelRSI;
