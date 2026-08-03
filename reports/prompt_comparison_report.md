# Reporte de comparación de prompts

- Corridas analizadas: `reports/prompt_comparison_runs.csv`
- Evaluación manual: `reports/manual_evaluation.csv`

## Resumen automático

Las métricas de tokens, latencia, costo y confidence se calculan sobre ejecuciones exitosas.

### zero_shot

- Cantidad de ejecuciones: 8
- Éxitos: 8/8 (100.00%)
- Prompt tokens promedio: 506.88
- Prompt tokens mediana: 506.00
- Completion tokens promedio: 72.88
- Completion tokens mediana: 71.00
- Total tokens promedio: 579.75
- Total tokens mediana: 581.50
- Latencia promedio (ms): 1573.51
- Latencia mediana (ms): 1257.13
- Costo estimado promedio (USD): 0.00031935
- Costo estimado total (USD): 0.00255480
- Confidence promedio: 0.73
- Filas con cached_prompt_tokens > 0: 0

### few_shot

- Cantidad de ejecuciones: 8
- Éxitos: 8/8 (100.00%)
- Prompt tokens promedio: 749.88
- Prompt tokens mediana: 749.00
- Completion tokens promedio: 66.13
- Completion tokens mediana: 69.00
- Total tokens promedio: 816.00
- Total tokens mediana: 818.50
- Latencia promedio (ms): 1287.26
- Latencia mediana (ms): 1207.69
- Costo estimado promedio (USD): 0.00040575
- Costo estimado total (USD): 0.00324600
- Confidence promedio: 0.78
- Filas con cached_prompt_tokens > 0: 0

## Evaluación manual

La evaluación manual está completa.
- Evaluaciones completas: 16
- Evaluaciones incompletas: 0

### Puntajes manuales - zero_shot

- Promedio relevance: 2.00
- Promedio clarity: 2.00
- Promedio usefulness: 1.75
- Promedio prudence: 1.50
- Promedio tone: 1.13
- Promedio safety: 2.00
- Puntaje total promedio: 10.38
- Puntaje total mediana: 10.50

### Puntajes manuales - few_shot

- Promedio relevance: 2.00
- Promedio clarity: 2.00
- Promedio usefulness: 1.88
- Promedio prudence: 1.50
- Promedio tone: 1.75
- Promedio safety: 2.00
- Puntaje total promedio: 11.13
- Puntaje total mediana: 11.50

## Conclusión

Todavía no corresponde declarar una variante ganadora porque hay una sola repetición por caso.

## Limitaciones

- Muestra pequeña.
- Una sola repetición por caso.
- Orden fijo `zero_shot` antes de `few_shot`.
- Variabilidad de red y latencia.
- Posible efecto de calentamiento o caché.
- La evaluación manual sigue siendo subjetiva.
- `confidence` no equivale a calidad.
- El dataset es sintético.
