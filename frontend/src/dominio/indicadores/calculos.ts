export interface PuntoIndicador {
  timestamp: string;
  valor: number;
}

export function calcularMediaMovil(valores: number[], periodo: number): (number | null)[] {
  if (!Number.isInteger(periodo) || periodo <= 0) return valores.map(() => null);
  return valores.map((_, indice) => {
    if (indice + 1 < periodo) return null;
    const ventana = valores.slice(indice + 1 - periodo, indice + 1);
    return ventana.reduce((suma, valor) => suma + valor, 0) / periodo;
  });
}

const PERIODO_RSI_PREDETERMINADO = 14;
const RSI_NEUTRO = 50;
const RSI_MAXIMO = 100;
const RSI_MINIMO = 0;
const PERIODO_MACD_RAPIDO = 12;
const PERIODO_MACD_LENTO = 26;
const PERIODO_MACD_SENAL = 9;

function calcularRsiDesdeMedias(gananciaMedia: number, perdidaMedia: number): number {
  if (perdidaMedia === 0) return gananciaMedia === 0 ? RSI_NEUTRO : RSI_MAXIMO;
  if (gananciaMedia === 0) return RSI_MINIMO;
  return RSI_MAXIMO - RSI_MAXIMO / (1 + gananciaMedia / perdidaMedia);
}

export function calcularRsi(valores: number[], periodo = PERIODO_RSI_PREDETERMINADO): (number | null)[] {
  const resultado: (number | null)[] = valores.map(() => null);
  if (!Number.isInteger(periodo) || periodo <= 0 || valores.length <= periodo) return resultado;
  let ganancias = 0;
  let perdidas = 0;
  for (let indice = 1; indice <= periodo; indice += 1) {
    const cambio = (valores[indice] ?? 0) - (valores[indice - 1] ?? 0);
    ganancias += Math.max(cambio, 0);
    perdidas += Math.max(-cambio, 0);
  }
  let gananciaMedia = ganancias / periodo;
  let perdidaMedia = perdidas / periodo;
  resultado[periodo] = calcularRsiDesdeMedias(gananciaMedia, perdidaMedia);
  for (let indice = periodo + 1; indice < valores.length; indice += 1) {
    const cambio = (valores[indice] ?? 0) - (valores[indice - 1] ?? 0);
    gananciaMedia = (gananciaMedia * (periodo - 1) + Math.max(cambio, 0)) / periodo;
    perdidaMedia = (perdidaMedia * (periodo - 1) + Math.max(-cambio, 0)) / periodo;
    resultado[indice] = calcularRsiDesdeMedias(gananciaMedia, perdidaMedia);
  }
  return resultado;
}

export function calcularMacd(valores: number[], periodoRapido = PERIODO_MACD_RAPIDO, periodoLento = PERIODO_MACD_LENTO, periodoSenal = PERIODO_MACD_SENAL) {
  const periodosValidos = [periodoRapido, periodoLento, periodoSenal].every((periodo) => Number.isInteger(periodo) && periodo > 0) && periodoRapido < periodoLento;
  if (!periodosValidos) {
    const vacio = valores.map(() => null);
    return { macd: vacio, senal: [...vacio], histograma: [...vacio] };
  }
  const calcularEma = (datos: number[], periodo: number): (number | null)[] => {
    const salida: (number | null)[] = datos.map(() => null);
    if (datos.length < periodo || periodo <= 0) return salida;
    const factor = 2 / (periodo + 1);
    let ema = datos.slice(0, periodo).reduce((suma, valor) => suma + valor, 0) / periodo;
    salida[periodo - 1] = ema;
    for (let indice = periodo; indice < datos.length; indice += 1) {
      ema = (datos[indice] ?? 0) * factor + ema * (1 - factor);
      salida[indice] = ema;
    }
    return salida;
  };
  const rapido = calcularEma(valores, periodoRapido);
  const lento = calcularEma(valores, periodoLento);
  const macd = valores.map((_, indice) => {
    const valorRapido = rapido[indice] ?? null;
    const valorLento = lento[indice] ?? null;
    return valorRapido === null || valorLento === null ? null : valorRapido - valorLento;
  });
  const puntosValidos = macd.map((valor, indice) => ({ valor, indice })).filter((punto): punto is { valor: number; indice: number } => punto.valor !== null);
  const senalCompacta = calcularEma(puntosValidos.map((punto) => punto.valor), periodoSenal);
  const senal: (number | null)[] = valores.map(() => null);
  puntosValidos.forEach((punto, indice) => { senal[punto.indice] = senalCompacta[indice] ?? null; });
  const histograma = macd.map((valor, indice) => {
    const valorSenal = senal[indice] ?? null;
    return valor === null || valorSenal === null ? null : valor - valorSenal;
  });
  return { macd, senal, histograma };
}
