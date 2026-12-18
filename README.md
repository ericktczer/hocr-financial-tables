# hocr-tables: de un hOCR a una tabla financiera que cuadra

Reconstrucción de balances generales a partir de archivos **hOCR** (Google Document AI) y
escritura en CSV ancho y largo. Prueba técnica para el puesto de Ingeniera de IA
(Bluetab / IBM).

## 1. Problema y enfoque

El OCR entrega palabras sueltas con coordenadas, fuera de orden de lectura y con ruido:
signos `$` leídos como `69`, `555` o `S`; números partidos en grupos; signos negativos
separados; ceros escritos como `0-`. El enfoque es **geométrico y determinístico**:
reconstruir renglones y columnas con la posición de cada palabra. Después, **dejar que la
contabilidad lo verifique**: cada total debe ser la suma de sus partidas y el activo debe
igualar al pasivo más el capital. Esas identidades validan cada monto, corrigen lecturas
dudosas y marcan lo que no se puede confirmar. Un LLM (Gemini) es un **revisor opcional**
de los bloques que no cuadran, nunca el motor, y su propuesta se vuelve a validar con
código.

```mermaid
flowchart LR
    A[hOCR] --> B[F1 Parseo<br/>palabras + bbox]
    B --> C[F2 Tokens<br/>NUM / YEAR / NOTE / $ / TEXT]
    C --> D[F3-F4 Layout<br/>deskew, zona, paneles,<br/>renglones, columnas]
    D --> E[F5 Estructura<br/>conceptos, secciones,<br/>niveles, totales]
    E --> F[F6 Validación<br/>identidades contables]
    F -->|no cuadra| G[Checksum de lecturas<br/>ambiguas]
    G -->|no cuadra| H[Única confusión de dígito<br/>que cuadra el documento]
    H -->|varias o ninguna| I[Revisor LLM opcional<br/>Gemini + JSON Schema]
    I --> J{¿Cuadra y es<br/>plausible?}
    J -->|sí| K[Corregido]
    J -->|no| L[Pendiente,<br/>marcado]
    F -->|cuadra| M[F8 CSV ancho y largo<br/>+ reporte + overlay]
    K --> M
    L --> M
```

## 2. Cómo correrlo

Requiere Python ≥ 3.10. Con [uv](https://docs.astral.sh/uv/):

```bash
uv sync                                   # motor base
uv sync --extra viz --extra llm           # overlays y capa Gemini (opcionales)
```

O con pip: `pip install -e ".[viz,llm]"`.

**Insumos.** Los archivos del ejercicio no se publican en este repositorio. Para
reproducir los resultados, copia en `data/` los hOCR (`1C_5.hocr`, `3T_4.hocr`,
`1E_1.hocr`) y, para los overlays, los PDF (`1C.PDF`, `3T.pdf`, `1E.pdf`). Los CSV,
reportes y overlays ya generados están en `output/` y `docs/img/`.

**Línea de comandos**

```bash
python -m hocr_tables data/*.hocr --out output/          # CSV, analítico, consolidado y reporte
python -m hocr_tables data/*.hocr --out output/ --viz    # + overlay en docs/img/
python -m hocr_tables data/*.hocr --out output/ --llm    # + concepto_estandar y revisor LLM
```

**Como función**

```python
from hocr_tables import hocr_to_csv

wide_path = hocr_to_csv("data/1C_5.hocr", output_dir="output", use_llm=False)
```

Hay dos familias de salida, para dos usos distintos:

| Archivo | Para qué | Contenido |
|---|---|---|
| `<nombre>_wide.csv` | Auditoría | La tabla como se ve en el PDF: un renglón por concepto (totales incluidos) y una columna por columna de montos (`2019`, `2018`; o `2021_detalle`, `2021_subtotal` cuando no hay año por columna). |
| `<nombre>_long.csv` | Auditoría | Un renglón por monto, con su procedencia: texto leído por el OCR, ubicación en la página, validación y corrección. |
| `<nombre>_reporte.md` | Auditoría | Identidades verificadas, correcciones con valor antes y después, pendientes. |
| `<nombre>_analitico.csv` | **Análisis** | Un renglón por partida y periodo, **sin totales** y con el signo contable aplicado: sumar por sección reproduce los totales del documento. Sin metadatos del OCR. |
| `balances.csv` | **Análisis** | Los analíticos de todos los archivos procesados, juntos (lo escribe la línea de comandos). |

Los CSV van en UTF-8 con BOM (Excel muestra los acentos) y los montos sin separadores de
miles. Una celda con "-" en el PDF queda vacía; solo al validar se cuenta como 0.

Ejemplo de análisis:

```python
import pandas as pd

balances = pd.read_csv("output/balances.csv", encoding="utf-8-sig")
balances.groupby(["archivo", "seccion", "periodo"])["valor"].sum()      # = totales del PDF
balances.pivot_table(index="concepto", columns="periodo", values="valor")  # comparar años
```

### Diccionario de campos

| Campo | Archivos | Significado |
|---|---|---|
| `archivo` | long, analítico | hOCR de origen. |
| `panel` | wide, long | Bloque de la página cuando activo y pasivo van lado a lado (`Activo`, `Pasivo`); `principal` si hay uno solo. |
| `seccion` | todos | Sección principal tal como la titula el documento (`Activo`, `Pasivo y capital contable`). En 1E el documento titula `PASIVO` a todo el lado derecho, capital incluido; el capital se distingue por `subseccion`. |
| `subseccion` | todos | Bloque dentro de la sección (`Activo circulante`, `Capital contable`); vacío si la partida cuelga directo de la sección. |
| `concepto` | todos | Texto del renglón. Si un total no tiene etiqueta en el PDF, se nombra con su sección (`Total Activo circulante`). |
| `concepto_estandar` | todos, con `--llm` | Categoría sugerida por Gemini de un catálogo cerrado. Es una sugerencia, sin verificación contable. |
| `nivel` | wide, long | Profundidad visual del renglón por su sangría (0, 1, 2); en 1E también cuenta la columna (detalle está un nivel abajo de subtotal). |
| `es_total` | wide, long | `True` si es total o subtotal: lo dice su etiqueta ("total", "suma") o su monto es la suma de los de arriba. En el CSV largo se evalúa por monto. |
| `nota` | wide, long | Referencia a las notas de los estados financieros, por ejemplo `(Nota 4)`. |
| `columna` | long | Columna de montos de origen (`2019`, `2021_detalle`). |
| `periodo` | analítico | Año de la columna; en 1E, detalle y subtotal se juntan en `2021`. |
| `valor` | long, analítico | Monto final. En el analítico, los renglones que restan ("(Menos) Depreciación") van en negativo. |
| `valor_raw` | long | Texto tal como lo leyó el OCR (`2.667 111`). |
| `corregido` | long | `True` si `valor` difiere de la lectura del OCR. |
| `metodo_correccion` | long | Vacío si no se cambió; `checksum` (había dos lecturas posibles y la suma eligió), `confusion_ocr` (un dígito confundido, única corrección que cuadra todo el documento), `llm` (propuesta de Gemini verificada), `llm_rechazado` (Gemini propuso algo que no pasó la verificación; se conserva el original). |
| `validacion` | long | `validado` (participa en una suma que cuadra), `no_cuadra` (total que no coincide), `sin_validar` (no se pudo comprobar). |
| `bbox` | long | Ubicación del monto en la página, en píxeles: `x0 y0 x1 y1` (izquierda, arriba, derecha, abajo). Permite encontrarlo en el PDF. |

**Capa LLM.** Lee la clave de `GEMINI_API_KEY` y el modelo de `GEMINI_MODEL` (por omisión
`gemini-3.5-flash-lite`, verificado en la documentación oficial de Google). Las respuestas
se guardan en `.cache/llm/` y se versionan: `--llm` funciona **sin clave** con los tres
archivos del ejercicio. Sin clave, sin el paquete o si la API falla, el programa muestra un
aviso y sigue sin LLM.

**Pruebas**

```bash
uv run pytest        # 98 pruebas, ninguna llama a la API (sin data/ corren 54 y se omiten las de punta a punta)
uv run ruff check .
```

## 3. Decisiones de diseño

| Decisión | Alternativa descartada | Por qué |
|---|---|---|
| Trabajar con **palabras** (`ocrx_word`) | Usar las líneas (`ocr_line`) del OCR | En estos hOCR las líneas no siguen el orden de lectura y no contienen a sus palabras (son hermanas en el árbol). Las palabras traen su propia caja, que es lo confiable. |
| Agrupar columnas por el **borde derecho** (`x1`) | El centro de la caja | Los montos se alinean a la derecha: `1,245` y `4,541,271` comparten `x1`, pero sus centros están lejos. |
| Columnas por **huecos en `x1`** (1D, umbral = 1 × altura mediana de palabra) | KMeans | KMeans necesita saber cuántas columnas hay. Cortar por huecos equivale a DBSCAN 1D con `min_samples=1`, sin agregar scikit-learn y en O(n log n). |
| Paneles (activo \| pasivo lado a lado) por **huecos en la ocupación horizontal del texto** | Usar también los montos | Los montos llenan el espacio entre paneles. Solo el texto deja ver el corredor vacío. |
| Tolerancia de renglón **0.75 × altura mediana** | 0.5 (la sugerida) | En 1E, concepto y monto del mismo renglón están desfasados hasta 17 px. Con 0.5 se separaban. |
| Totales por palabra clave `total` / `suma`, o por **suma que coincide** | Incluir "neto" | "Inventarios - Neto" es una partida, no un total. Los totales sin etiqueta se detectan porque su monto es la suma de los de arriba. |
| Unir etiquetas de dos líneas solo si la segunda **empieza en minúscula** | Unir por sangría | La sangría también separa partidas hermanas. La minúscula es una señal tipográfica clara de continuación. |
| Todo umbral es **relativo** (altura mediana de palabra, ancho por carácter) | Píxeles fijos | Los tres archivos tienen resoluciones y orientaciones distintas. No hay ninguna coordenada ni nombre de archivo en el código. |
| `$` mal leído: **regex + geometría** (caja invertida o ancho por carácter < 60 % de la mediana) | Solo regex | `69` puede ser un `$` o el inicio real de `69,902,517`. La forma de la caja distingue los dos casos. |
| Autocorrección en orden: **checksum → única confusión de dígito → LLM** | Mandar al LLM todo lo que no cuadra | Lo que el código puede comprobar lo resuelve el código. El LLM solo desempata, y aun así su respuesta pasa por los mismos filtros. |
| Una corrección se acepta solo si **cuadra el documento completo** y es la **única** | Que cuadre la identidad local | Un subtotal mal leído rompe su suma y la de su total padre. Arreglar solo la primera elegía el monto equivocado en 24 de ~1,650 errores simulados; ahora en 0 de 1,632. |
| **LLM como revisor**, con salida estructurada y re-validación | LLM como extractor de la tabla | Un LLM puede inventar un número plausible. Un banco necesita saber por qué cada valor es el que es. |

## 4. Resultados

Con los tres archivos del ejercicio, sin LLM:

| Archivo | Renglones | Montos | Validados por una identidad | Correcciones automáticas | Correcciones del LLM | Pendientes | Activo = Pasivo + Capital |
|---|---:|---:|---:|---:|---:|---:|---|
| 1C_5 | 38 | 63 | 63 (100 %) | 0 | 0 | 0 | cuadra en 2019 y 2018 |
| 3T_4 | 29 | 48 | 48 (100 %) | 0 | 0 | 0 | no aplica (solo trae el activo) |
| 1E_1 | 42 | 24 | 24 (100 %) | 0 | 0 | 0 | cuadra (262,169,162.52) |

- **Cada monto se comparó a mano** contra el PDF renderizado: 135 de 135 coinciden. 24 de esos valores quedaron como pruebas "doradas" en `tests/test_end_to_end.py`, cada una anotada con el caso difícil que protege.
- La única lectura ambigua, `1965 387` en 3T (¿1,965,387 o 965,387?), la resolvió la identidad "Total PROPIEDAD, PLANTA Y EQUIPO [2019]": es **1,965,387**.
- **Tiempo por archivo** (mediana de 5 corridas, Python 3.11, CPU AMD x86-64 de 16 hilos, sin contar el arranque del intérprete): 1C 0.45 s (256 palabras), 3T 0.61 s (295), 1E 0.49 s (317).

**Robustez ante errores de OCR.** Como los archivos reales cuadran a la primera, la
autocorrección se midió simulando **todos** los errores posibles de un dígito confundible
(6↔8, 1↔7, 0↔8, …) en cada monto de los tres archivos:

| Resultado de 1,632 errores simulados | Casos |
|---|---:|
| Corregido al valor real por el código | 886 (54 %) |
| Detectado y marcado como pendiente (varias correcciones posibles) | 694 (43 %) |
| No detectable (el error no rompe ninguna identidad) | 52 (3 %) |
| **Corregido a un valor equivocado** | **0** |

Mediana de 0.22 s por documento con error.

**Overlays** (`--viz`): cada caja de monto se colorea según su columna, los renglones van
numerados, el ruido de `$` se marca en rojo y lo que quedó fuera de la tabla, en gris.

| 1C | 3T | 1E |
|---|---|---|
| ![1C](docs/img/1C_5_overlay.png) | ![3T](docs/img/3T_4_overlay.png) | ![1E](docs/img/1E_1_overlay.png) |

## 5. Dónde entra la IA

- **Agrupamiento no supervisado para la estructura.** Renglones, columnas y paneles salen
  de agrupar coordenadas en 1D con umbrales relativos, el equivalente a DBSCAN 1D. Es la
  parte que hace el trabajo pesado, y es determinística y explicable.
- **LLM con salida estructurada** (`google-genai`, esquema Pydantic → JSON Schema):
  - `review_block` revisa solo los bloques que no cuadran. Se le manda **el fragmento que
    falla** (conceptos, texto OCR, valor y caja de hasta 12 montos y su total) y las sumas ya
    calculadas, nunca el documento.
  - `map_to_standard` sugiere un `concepto_estandar` de un catálogo cerrado de 38
    categorías (un `Literal`, así que el modelo no puede inventar una categoría).
- **Por qué es auditable.** Cada monto del CSV largo dice cómo se obtuvo: `validacion`
  (`validado`, `no_cuadra`, `sin_validar`) y `metodo_correccion` (`checksum`,
  `confusion_ocr`, `llm`, `llm_rechazado`). Una corrección del LLM solo entra si cumple
  dos reglas que verifica el código: hace cuadrar el documento y es una confusión de
  dígitos plausible respecto a lo que leyó el OCR. **El LLM nunca tiene la última
  palabra.**
- **Privacidad.** Para un banco importa qué sale del perímetro. Aquí sale solo el
  fragmento que no cuadra y, para el catálogo, los nombres de concepto sin montos. Ojo:
  en el nivel gratuito de la API de Gemini, Google puede usar los datos para mejorar sus
  productos; en producción se usaría un plan de pago o Vertex AI, que no los usa para
  entrenar, o un modelo desplegado dentro del banco.

### Lo que aprendí del LLM

Como ningún archivo real necesitó al revisor, `scripts/demo_llm.py` altera en memoria
un monto de 1C y deja que el flujo normal llegue a Gemini. La evidencia está en `docs/`:

1. **Primer intento: Gemini sumó mal.** Con 166,380 leído como 186,380, dijo que la
   diferencia era 20,015 (era exactamente 20,000) y no propuso nada
   ([respuesta](docs/demo_llm_intento1_respuesta.json)). *Cambio:* ahora el código hace
   las sumas y se las da al modelo.
2. **Segundo intento: Gemini "corrigió" un monto correcto.** Propuso 2,848,131 →
   2,828,131, que también hace cuadrar la suma, con una justificación sin sentido. La
   re-validación **lo aceptó**, porque con una sola identidad cualquier monto ajustado por
   la diferencia la hace cuadrar ([respuesta](docs/demo_llm_intento2_respuesta.json)).
   *Cambio:* el código busca la única confusión de dígito que cuadra el documento entero,
   y una propuesta del LLM solo se acepta si es una confusión plausible.
3. **Hoy** ([resultado](docs/demo_llm.md)):
   - *Escenario A* (6 leído como 8): lo resuelve el código, sin LLM.
   - *Escenario B* (7 leído como 1): hay dos correcciones igual de válidas (11,289 →
     17,289 o 101,606 → 107,606). El código no adivina y pregunta. Gemini propone
     101,606 → 95,606; el filtro la **rechaza** y el monto queda pendiente.

Conclusión: sin ver la imagen, el LLM no tiene información para decidir entre dos
lecturas igual de plausibles. Su valor real estaría en un revisor **multimodal** (ver
siguientes pasos). Las protecciones son lo que hace seguro incluirlo.

## 6. Limitaciones y siguientes pasos

- **Muestra pequeña.** Tres balances de una página. Las reglas son generales (ningún
  umbral ni nombre depende de un archivo), pero falta probarlas con más formatos: estados
  de resultados, varias páginas, tablas con bordes o columnas de porcentaje.
- **Una página.** Se supone una página por archivo (las dimensiones se toman de la
  primera). Para varias páginas habría que procesarlas por separado y continuar la pila de
  totales pendientes de una a otra.
- **Errores no detectables.** Si un error no rompe ninguna identidad (3 % de los casos
  simulados, por ejemplo en un renglón que no participa en ninguna suma), no hay forma de
  detectarlo sin otra fuente.
- **`concepto_estandar` es una sugerencia** sin verificación contable. Error conocido:
  "(Menos) Depreciación acumulada" de 3T sale como `otro`.
- **Siguientes pasos.**
  - Revisor multimodal: mandar a Gemini el recorte del PDF de solo las celdas en duda
    para desempatar con la imagen.
  - Comparar el layout con modelos entrenados para esto (LayoutLMv3, Table Transformer)
    cuando haya más formatos o tablas con bordes.
  - Rendimiento: el motor recorre renglones con `iterrows`; vectorizar F5 y F6 bajaría
    los ~0.5 s por archivo.

## 7. Estructura del repositorio

```
src/hocr_tables/
├── parser.py       # F1 hOCR → palabras con caja; une números partidos, signos y notas
├── tokens.py       # F2 categorías, normalización de montos, confusiones de dígitos
├── layout.py       # F3-F4 deskew, zona de la tabla, paneles, renglones, columnas
├── structure.py    # F5 conceptos, secciones, niveles, totales, reasignaciones
├── validation.py   # F6 identidades, checksum, confusiones, revisor LLM, reporte
├── llm.py          # F7 Gemini: revisor de bloques y catálogo (import perezoso)
├── export.py       # F8 CSV de auditoría (ancho y largo) y de análisis
├── pipeline.py     # hocr_to_csv
├── viz.py          # overlay de cajas sobre el PDF
└── cli.py          # python -m hocr_tables
data/               # insumos del ejercicio (no versionados)
output/             # CSV, analíticos, balances.csv y reportes generados
docs/               # overlays y evidencia de la demo del LLM
scripts/demo_llm.py # errores de OCR simulados para la demo
tests/              # 98 pruebas, sin red
```

## 8. Nota de transparencia

Usé asistentes de IA (Claude Code) durante el desarrollo; revisé y aprobé las decisiones
de diseño fase por fase. Cada resultado está verificado de tres formas
independientes: las identidades contables, la comparación celda por celda contra los PDF
renderizados y 98 pruebas automáticas que no dependen de ninguna API.
