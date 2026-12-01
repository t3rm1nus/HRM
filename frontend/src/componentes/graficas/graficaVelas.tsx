import { useEffect, useRef } from 'react';
import { CandlestickSeries, ColorType, createChart, HistogramSeries, TickMarkType, type Time, type UTCTimestamp } from 'lightweight-charts';
import { ZONA_LOCAL, formatearFechaHora, formatearMarcaEje, type PreferenciaZona, type TipoMarca } from '../../dominio/zonaHoraria';
import { ALTURA_GRAFICA_PREDETERMINADA, MILISEGUNDOS_POR_SEGUNDO } from '../../dominio/constantes';

export interface GraficaVelasProps {
  simbolo: string;
  candles: { timestamp: string; open: number; high: number; low: number; close: number; volume?: number }[];
  width?: number;
  height?: number;
  theme?: 'light' | 'dark';
  showVolume?: boolean;
  crosshairSource?: string;
  onPriceChange?: (price: number, timestamp: string) => void;
  zonaHoraria?: PreferenciaZona;
}

const TIPO_MARCA: Record<TickMarkType, TipoMarca> = {
  [TickMarkType.Year]: 'anio',
  [TickMarkType.Month]: 'mes',
  [TickMarkType.DayOfMonth]: 'dia',
  [TickMarkType.Time]: 'hora',
  [TickMarkType.TimeWithSeconds]: 'hora',
};

const segundosDe = (tiempo: Time): number => (typeof tiempo === 'number' ? tiempo : 0);

function convertirTiempo(timestamp: string): UTCTimestamp {
  const milisegundos = new Date(timestamp).getTime();
  if (!Number.isFinite(milisegundos)) throw new Error(`Timestamp de vela no válido: ${timestamp}`);
  return Math.floor(milisegundos / MILISEGUNDOS_POR_SEGUNDO) as UTCTimestamp;
}

export const GraficaVelas = ({ simbolo, candles, width, height = ALTURA_GRAFICA_PREDETERMINADA, theme = 'dark', showVolume = true, onPriceChange, zonaHoraria = ZONA_LOCAL }: GraficaVelasProps) => {
  const contenedorRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const contenedor = contenedorRef.current;
    if (!contenedor) return undefined;

    const oscuro = theme === 'dark';
    const grafica = createChart(contenedor, {
      width: contenedor.clientWidth,
      height,
      layout: {
        background: { type: ColorType.Solid, color: oscuro ? '#111827' : '#FFFFFF' },
        textColor: oscuro ? '#F9FAFB' : '#111827',
      },
      grid: {
        vertLines: { color: oscuro ? '#374151' : '#E5E7EB' },
        horzLines: { color: oscuro ? '#374151' : '#E5E7EB' },
      },
      rightPriceScale: { borderVisible: false },
      localization: { timeFormatter: (tiempo: Time) => formatearFechaHora(segundosDe(tiempo), zonaHoraria) },
      timeScale: {
        borderVisible: false, timeVisible: true, secondsVisible: false,
        tickMarkFormatter: (tiempo: Time, tipo: TickMarkType) =>
          formatearMarcaEje(segundosDe(tiempo), TIPO_MARCA[tipo], zonaHoraria),
      },
    });

    const velas = grafica.addSeries(CandlestickSeries, {
      upColor: '#10B981', downColor: '#EF4444', borderUpColor: '#10B981',
      borderDownColor: '#EF4444', wickUpColor: '#10B981', wickDownColor: '#EF4444',
    });
    velas.setData(candles.map((vela) => ({
      time: convertirTiempo(vela.timestamp), open: vela.open, high: vela.high,
      low: vela.low, close: vela.close,
    })));

    if (showVolume) {
      const volumen = grafica.addSeries(HistogramSeries, {
        priceFormat: { type: 'volume' }, priceScaleId: '',
      });
      volumen.priceScale().applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
      volumen.setData(candles.filter((vela) => vela.volume !== undefined).map((vela) => ({
        time: convertirTiempo(vela.timestamp), value: vela.volume ?? 0,
        color: vela.close >= vela.open ? '#10B98166' : '#EF444466',
      })));
    }

    grafica.timeScale().fitContent();
    if (onPriceChange) {
      grafica.subscribeCrosshairMove((evento) => {
        const punto = evento.seriesData.get(velas);
        if (punto && 'close' in punto && typeof evento.time === 'number') {
          onPriceChange(punto.close, new Date(evento.time * MILISEGUNDOS_POR_SEGUNDO).toISOString());
        }
      });
    }

    const observador = new ResizeObserver((entradas) => {
      const ancho = entradas[0]?.contentRect.width;
      if (ancho && ancho > 0) grafica.applyOptions({ width: ancho });
    });
    observador.observe(contenedor);

    return () => {
      observador.disconnect();
      grafica.remove();
    };
  }, [candles, height, theme, showVolume, onPriceChange, zonaHoraria]);

  return (
    <section className="w-full rounded-md border border-gray-200 p-4">
      <h3 className="mb-2 text-sm font-medium">{simbolo}</h3>
      <div ref={contenedorRef} className="max-w-full" style={{ width: width ? `${width}px` : '100%', height }} />
    </section>
  );
};

export default GraficaVelas;
