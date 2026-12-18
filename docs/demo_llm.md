# Demostración de la autocorrección y del revisor LLM

Generado por `scripts/demo_llm.py`. Los tres estados reales cuadran sin
correcciones, así que aquí se simulan errores de OCR alterando **en memoria**
un monto de 1C. Orden de la autocorrección: checksum de lecturas ambiguas →
única confusión de dígitos que cuadra todo el documento → revisor LLM, cuya
propuesta se acepta solo si cuadra y es una confusión de dígitos plausible.

## Escenario A: un 6 leído como 8; una sola corrección cuadra el documento

| | |
|---|---|
| Monto alterado | Participación de los trabajadores en las utilidades [2018] |
| Valor real (PDF) | 166,380 |
| Lectura simulada | 186,380 |
| Valor final | 166,380 |
| Método de corrección | `confusion_ocr` |
| Validación | `validado` |
| ¿Recuperó el valor real? | sí |

### Correcciones

| Concepto | Columna | Texto OCR | Antes | Después | Método |
|---|---|---|---:|---:|---|
| Participación de los trabajadores en las utilidades | 2018 | `186,380` | 186,380.00 | 166,380.00 | confusion_ocr |

### Revisiones del LLM (solo bloques que no cuadraban)

Ninguna.

### Pendientes (no cuadran)

Ninguno.


## Escenario B: varias correcciones de un dígito cuadran; decide el LLM

| | |
|---|---|
| Monto alterado | Pagos anticipados [2019] |
| Valor real (PDF) | 17,289 |
| Lectura simulada | 11,289 |
| Valor final | 11,289 |
| Método de corrección | `ninguno` |
| Validación | `sin_validar` |
| ¿Recuperó el valor real? | **no** |

### Correcciones

Ninguna.

### Revisiones del LLM (solo bloques que no cuadraban)

- Total Activo circulante [2019]: propuesta RECHAZADA, no es una confusión de dígitos plausible respecto al texto OCR (95,606.00 (índice 0))

### Pendientes (no cuadran)

- Total Activo circulante [2019]: no es la suma de los montos de arriba

