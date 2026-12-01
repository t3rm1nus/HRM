import React from 'react';

export interface Columna<T> {
  clave: string;
  titulo: string;
  ancho?: string;
  sortable?: boolean;
  render?: (valor: unknown, fila: T) => React.ReactNode;
}

export interface TablaDatosProps<T> {
  datos: T[];
  columnas: Columna<T>[];
  porPagina?: number;
  exportable?: boolean;
  onExportar?: () => void;
  cargando?: boolean;
  vacio?: string;
  error?: string;
  ordenable?: boolean;
  filtrable?: boolean;
  filtro?: string;
  onFiltroChange?: (filtro: string) => void;
  onOrdenChange?: (columna: string, direccion: 'asc' | 'desc') => void;
}

type Direccion = 'asc' | 'desc';
type Fila = Record<string, unknown>;

const POR_PAGINA_PREDETERMINADO = 10;
const NOMBRE_ARCHIVO_CSV = 'datos.csv';
const ESTILO_BOTON_SECUNDARIO = 'px-3 py-1.5 text-sm text-gray-700 bg-gray-100 rounded-lg hover:bg-gray-200';

const formatearValorCelda = (valor: unknown): React.ReactNode => {
  if (valor === null || valor === undefined) return null;
  if (React.isValidElement(valor)) return valor;
  return typeof valor === 'object' ? JSON.stringify(valor) : String(valor);
};

const formatearValorCSV = (valor: unknown): string =>
  typeof valor === 'string' ? `"${valor}"` : String(valor ?? '');

const construirContenidoCSV = <T extends Fila>(columnas: Columna<T>[], datos: T[]): string => {
  const cabecera = columnas.map((columna) => columna.titulo).join(',');
  const filas = datos.map((fila) =>
    columnas.map((columna) => formatearValorCSV(fila[columna.clave])).join(','),
  );
  return [cabecera, ...filas].join('\n');
};

const descargarArchivoCSV = (contenido: string): void => {
  const blob = new Blob([contenido], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const enlace = document.createElement('a');
  enlace.href = url;
  enlace.download = NOMBRE_ARCHIVO_CSV;
  enlace.click();
  URL.revokeObjectURL(url);
};

const calcularDireccionSiguiente = (
  columnaActual: string | null,
  direccionActual: Direccion,
  columnaNueva: string,
): Direccion => (columnaActual === columnaNueva && direccionActual === 'asc' ? 'desc' : 'asc');

const MensajeCentrado: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <div className="flex flex-col items-center justify-center py-8">{children}</div>
);

const IndicadorCarga: React.FC = () => (
  <div className="flex items-center justify-center py-8">
    <div className="h-8 w-8 animate-spin rounded-full border-2 border-blue-500 border-t-transparent" />
  </div>
);

const CampoFiltro: React.FC<{ valor: string; alCambiar?: ((valor: string) => void) | undefined }> = ({ valor, alCambiar }) => (
  <div className="p-4 border-b border-gray-200">
    <input
      type="text"
      value={valor}
      onChange={(evento) => alCambiar?.(evento.target.value)}
      placeholder="Filtrar..."
      className="w-full px-3 py-2 border border-gray-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-200"
      aria-label="Filtrar datos"
    />
  </div>
);

interface CabeceraTablaProps<T> {
  columnas: Columna<T>[];
  ordenable: boolean;
  ordenColumna: string | null;
  ordenDireccion: Direccion;
  alOrdenar: (columna: string) => void;
}

const CabeceraTabla = <T,>({ columnas, ordenable, ordenColumna, ordenDireccion, alOrdenar }: CabeceraTablaProps<T>) => (
  <thead className="bg-gray-50">
    <tr>
      {columnas.map((columna) => {
        const esOrdenable = ordenable && Boolean(columna.sortable);
        return (
          <th
            key={columna.clave}
            className={`px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider ${esOrdenable ? 'cursor-pointer hover:bg-gray-100' : ''}`}
            onClick={() => columna.sortable && alOrdenar(columna.clave)}
            style={columna.ancho ? { width: columna.ancho } : undefined}
          >
            <div className="flex items-center gap-1">
              {columna.titulo}
              {esOrdenable && ordenColumna === columna.clave && <span>{ordenDireccion === 'asc' ? '↑' : '↓'}</span>}
            </div>
          </th>
        );
      })}
    </tr>
  </thead>
);

const CuerpoTabla = <T extends Fila>({ columnas, filas }: { columnas: Columna<T>[]; filas: T[] }) => (
  <tbody className="bg-white divide-y divide-gray-200">
    {filas.map((fila, indice) => (
      <tr key={indice} className="hover:bg-gray-50">
        {columnas.map((columna) => (
          <td key={columna.clave} className="px-4 py-3 text-sm text-gray-600">
            {columna.render ? columna.render(fila[columna.clave], fila) : formatearValorCelda(fila[columna.clave])}
          </td>
        ))}
      </tr>
    ))}
  </tbody>
);

interface PaginadorProps {
  paginaActual: number;
  totalPaginas: number;
  alCambiarPagina: (pagina: number) => void;
}

const Paginador: React.FC<PaginadorProps> = ({ paginaActual, totalPaginas, alCambiarPagina }) => (
  <div className="flex gap-1">
    <button
      type="button"
      className={`${ESTILO_BOTON_SECUNDARIO} disabled:opacity-50`}
      onClick={() => alCambiarPagina(Math.max(1, paginaActual - 1))}
      disabled={paginaActual === 1}
    >
      ←
    </button>
    <span className="px-3 py-1.5 text-sm text-gray-700">
      {paginaActual} / {totalPaginas}
    </span>
    <button
      type="button"
      className={`${ESTILO_BOTON_SECUNDARIO} disabled:opacity-50`}
      onClick={() => alCambiarPagina(Math.min(totalPaginas, paginaActual + 1))}
      disabled={paginaActual === totalPaginas}
    >
      →
    </button>
  </div>
);

interface PieTablaProps extends PaginadorProps {
  totalRegistros: number;
  exportable: boolean;
  alExportar: () => void;
}

const PieTabla: React.FC<PieTablaProps> = ({ totalRegistros, exportable, alExportar, ...paginador }) => (
  <div className="flex items-center justify-between px-4 py-3 border-t border-gray-200">
    <span className="text-sm text-gray-500">{totalRegistros} registros</span>
    <div className="flex items-center gap-2">
      {exportable && (
        <button type="button" className={ESTILO_BOTON_SECUNDARIO} onClick={alExportar}>
          Exportar CSV
        </button>
      )}
      <Paginador {...paginador} />
    </div>
  </div>
);

const paginarDatos = <T,>(datos: T[], paginaActual: number, porPagina: number): T[] =>
  datos.slice((paginaActual - 1) * porPagina, paginaActual * porPagina);

export const TablaDatos = <T extends Fila>({
  datos,
  columnas,
  porPagina = POR_PAGINA_PREDETERMINADO,
  exportable = false,
  onExportar,
  cargando = false,
  vacio = 'No hay datos para mostrar',
  error,
  ordenable = false,
  filtrable = false,
  filtro = '',
  onFiltroChange,
  onOrdenChange,
}: TablaDatosProps<T>) => {
  const [paginaActual, setPaginaActual] = React.useState(1);
  const [ordenColumna, setOrdenColumna] = React.useState<string | null>(null);
  const [ordenDireccion, setOrdenDireccion] = React.useState<Direccion>('asc');

  const ordenarPorColumna = (columna: string): void => {
    if (!ordenable) return;
    const nuevaDireccion = calcularDireccionSiguiente(ordenColumna, ordenDireccion, columna);
    setOrdenColumna(columna);
    setOrdenDireccion(nuevaDireccion);
    onOrdenChange?.(columna, nuevaDireccion);
  };

  const exportarCSV = (): void => {
    if (onExportar) return onExportar();
    descargarArchivoCSV(construirContenidoCSV(columnas, datos));
  };

  if (cargando) return <IndicadorCarga />;
  if (error) return <MensajeCentrado><p className="text-sm text-red-600">{error}</p></MensajeCentrado>;
  if (datos.length === 0) return <MensajeCentrado><p className="text-sm text-gray-500">{vacio}</p></MensajeCentrado>;

  return (
    <div className="bg-white border border-gray-200 rounded-xl overflow-hidden">
      {filtrable && <CampoFiltro valor={filtro} alCambiar={onFiltroChange} />}
      <div className="overflow-x-auto">
        <table className="min-w-full divide-y divide-gray-200">
          <CabeceraTabla
            columnas={columnas}
            ordenable={ordenable}
            ordenColumna={ordenColumna}
            ordenDireccion={ordenDireccion}
            alOrdenar={ordenarPorColumna}
          />
          <CuerpoTabla columnas={columnas} filas={paginarDatos(datos, paginaActual, porPagina)} />
        </table>
      </div>
      <PieTabla
        totalRegistros={datos.length}
        exportable={exportable}
        alExportar={exportarCSV}
        paginaActual={paginaActual}
        totalPaginas={Math.ceil(datos.length / porPagina)}
        alCambiarPagina={setPaginaActual}
      />
    </div>
  );
};

export default TablaDatos;
