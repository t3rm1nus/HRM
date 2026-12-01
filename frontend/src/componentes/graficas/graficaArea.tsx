import { useMemo } from 'react';
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { ALTURA_GRAFICA_PREDETERMINADA } from '../../dominio/constantes';

export interface GraficaAreaProps {
  titulo: string;
  datos: { timestamp: string; valor: number }[];
  width?: number;
  height?: number;
  theme?: 'light' | 'dark';
  showGrid?: boolean;
  crosshairSource?: string;
  onAreaHover?: (valor: number, timestamp: string) => void;
}

export const GraficaArea = ({ titulo, datos, height = ALTURA_GRAFICA_PREDETERMINADA, theme = 'dark', showGrid = true, onAreaHover }: GraficaAreaProps) => {
  const datosOrdenados = useMemo(() => [...datos].sort((a, b) => a.timestamp.localeCompare(b.timestamp)), [datos]);
  const colorTexto = theme === 'dark' ? '#F9FAFB' : '#111827';
  return (
    <section className="w-full rounded-md border border-gray-200 p-4">
      <h3 className="mb-2 text-sm font-medium" style={{ color: colorTexto }}>{titulo}</h3>
      <div style={{ width: '100%', height }}>
        <ResponsiveContainer>
          <AreaChart data={datosOrdenados} onMouseMove={(evento) => {
            const indice = Number(evento?.activeTooltipIndex);
            const punto = Number.isInteger(indice) ? datosOrdenados[indice] : undefined;
            if (punto) onAreaHover?.(punto.valor, punto.timestamp);
          }}>
            {showGrid && <CartesianGrid strokeDasharray="3 3" stroke={theme === 'dark' ? '#374151' : '#E5E7EB'} />}
            <XAxis dataKey="timestamp" tick={{ fill: colorTexto, fontSize: 11 }} />
            <YAxis tick={{ fill: colorTexto, fontSize: 11 }} />
            <Tooltip />
            <Area type="monotone" dataKey="valor" name={titulo} stroke="#10B981" fill="#10B981" fillOpacity={0.18} isAnimationActive={false} />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
};

export default GraficaArea;
