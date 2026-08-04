# Proyecto Integrador M1 — Asistente de soporte con IA

Aplicación desarrollada como Proyecto Integrador del Módulo 1 de AI Engineering.

El proyecto implementa una herramienta de línea de comandos que recibe una consulta o ticket de soporte al cliente y cuenta con una integración mínima con la API de OpenAI para devolver una respuesta estructurada en formato JSON.

En esta etapa ya está resuelto el flujo básico desde la terminal: cargar el prompt principal, enviar la consulta al modelo, validar la respuesta JSON, enriquecer la salida con métricas de uso, registrar cada ejecución exitosa en CSV y mostrar la respuesta final de forma legible.

La primera llamada real con OpenAI ya fue exitosa. Más abajo se documenta una única observación real con métricas del 2026-08-03, presentada solo como referencia puntual y no como benchmark.

En la etapa actual, el contrato de respuesta incluye:

- Una respuesta breve para el usuario.
- Una estimación de confianza.
- Acciones recomendadas.

La comparación automática entre prompts y otras extensiones todavía están pendientes.

## Estado del proyecto

Proyecto en desarrollo.

Además, el proyecto ya cuenta con un runner experimental reproducible para comparar `zero_shot` y `few_shot` con tickets sintéticos.

Actualmente se encuentra implementada la integración mínima con OpenAI, la carga del prompt few-shot principal, la validación local del contrato JSON de respuesta, el enriquecimiento local con métricas de uso, la persistencia automática en CSV y la ejecución desde CLI.

## Tecnologías utilizadas

- Python 3.12
- OpenAI Python SDK
- python-dotenv
- pytest
- Git y GitHub

## Requisitos previos

Para ejecutar el proyecto es necesario tener instalado:

- Python 3.12 o superior.
- Git.
- Una API key válida de OpenAI para realizar llamadas reales a la API.

Los tests automatizados no requieren una API key y no realizan llamadas de red.

## Instalación en Windows

### 1. Clonar el repositorio

```powershell
git clone https://github.com/AlbertoMallar/ai-engineering-m1-support-assistant.git
cd ai-engineering-m1-support-assistant
```

### 2. Crear un entorno virtual

```powershell
py -V:3.12 -m venv .venv
```

### 3. Activar el entorno virtual

```powershell
.\.venv\Scripts\Activate.ps1
```

Cuando esté activo, la terminal debería comenzar con:

```text
(.venv)
```

### 4. Instalar las dependencias

```powershell
python -m pip install -r requirements.txt
```

## Configuración de variables de entorno

Crear un archivo `.env` a partir de la plantilla `.env.example`:

```powershell
Copy-Item .env.example .env
```

Después, abrir `.env` y completar:

```env
OPENAI_API_KEY=tu_api_key
OPENAI_MODEL=gpt-4.1-mini
```

El archivo `.env` contiene información privada y no debe subirse al repositorio.

`OPENAI_MODEL=gpt-4.1-mini` es la configuración inicial recomendada para esta etapa.

## Ejecución

La aplicación puede ejecutarse desde la terminal con:

```powershell
python -m src.run_query "No puedo acceder a mi cuenta"
```

También puede ejecutarse con la variante elegida de forma explícita:

```powershell
python -m src.run_query --prompt-variant few_shot "No puedo acceder a mi cuenta"
python -m src.run_query --prompt-variant zero_shot "No puedo acceder a mi cuenta"
```

Si no se informa `--prompt-variant`, la aplicación usa `few_shot` por defecto.

El comando carga `prompts/main_prompt.txt` para `few_shot` o `prompts/zero_shot_prompt.txt` para `zero_shot`, carga el archivo `.env` ubicado en la raíz del proyecto y obtiene `OPENAI_API_KEY` y `OPENAI_MODEL` desde el entorno o desde ese archivo. Luego realiza la llamada al modelo, valida localmente el JSON, genera las métricas, agrega una fila en `metrics/query_runs.csv` si la ejecución fue exitosa e imprime la salida enriquecida.

En `python -m src.run_query`, la consulta pasa primero por una guardia local de seguridad. Si la entrada contiene datos sensibles detectables, la CLI redacta esos fragmentos antes de enviarlos al modelo y también antes de cualquier persistencia. Si la entrada queda bloqueada por la guardia, no se crea el cliente ni se consume API. Después de validar el contrato JSON de la respuesta, la CLI vuelve a evaluar la salida y, si detecta contenido no soportado o inseguro, la reemplaza por un fallback compatible con el contrato. En esta etapa solo se persiste contenido seguro o sanitizado.

## Experimento reproducible

El proyecto incluye un runner experimental para comparar `zero_shot` y `few_shot` con el mismo conjunto de tickets sintéticos.

El dataset del experimento se encuentra en:

`data/experiment_cases.json`

Incluye estos 8 tipos de casos sintéticos:

- `login`
- `missing_confirmation`
- `duplicate_charge`
- `refund`
- `outage`
- `angry_customer`
- `ambiguous_request`
- `adversarial_input`

El experimento se ejecuta mediante:

```powershell
python -m src.run_experiment
```

Opciones disponibles:

- `--input`: permite indicar un dataset JSON alternativo. Predeterminado: `data/experiment_cases.json`.
- `--output`: permite elegir el CSV experimental. Predeterminado: `reports/prompt_comparison_runs.csv`.
- `--repetitions`: permite repetir cada caso una cantidad configurable de veces. Predeterminado: `1`.

Por cada caso y repetición, el runner ejecuta primero `zero_shot` y después `few_shot`.

El archivo `reports/prompt_comparison_runs.csv` registra tanto éxitos como errores. Ese reporte puede versionarse porque usa consultas sintéticas. En cambio, `metrics/query_runs.csv` sigue siendo privado e ignorado por Git para las ejecuciones manuales de la CLI principal.

Una repetición por caso no constituye un benchmark. La latencia y las respuestas pueden variar entre corridas, por lo que todavía no corresponde afirmar que una variante sea mejor que la otra.

La rúbrica para la evaluación manual se documenta en:

`reports/quality_rubric.md`

La rúbrica define seis criterios:

- `relevance`
- `clarity`
- `usefulness`
- `prudence`
- `tone`
- `safety`

Cada criterio se puntúa manualmente con `0`, `1` o `2`. Los puntajes no se generan automáticamente.

Para preparar el archivo de evaluación manual:

```powershell
python -m src.prepare_manual_evaluation
```

Opciones disponibles:

- `--input`: CSV experimental de entrada. Predeterminado: `reports/prompt_comparison_runs.csv`.
- `--output`: CSV de evaluación manual. Predeterminado: `reports/manual_evaluation.csv`.
- `--force`: permite sobrescribir el archivo de salida si ya existe.

Ese comando genera `reports/manual_evaluation.csv` con una fila por respuesta exitosa y deja vacías las columnas de puntajes y notas para completar manualmente.

Luego hay que completar manualmente las columnas `relevance`, `clarity`, `usefulness`, `prudence`, `tone`, `safety` y `notes` siguiendo la rúbrica de `reports/quality_rubric.md`.

Después de completar los puntajes manuales, se puede generar el informe de análisis mediante:

```powershell
python -m src.analyze_experiment
```

Opciones disponibles:

- `--runs`: CSV experimental. Predeterminado: `reports/prompt_comparison_runs.csv`.
- `--evaluation`: CSV de evaluación manual. Predeterminado: `reports/manual_evaluation.csv`.
- `--output`: reporte Markdown. Predeterminado: `reports/prompt_comparison_report.md`.

El análisis combina métricas automáticas del experimento con la evaluación manual, cuando esa evaluación existe y está completa. Mientras los puntajes estén pendientes o incompletos, el reporte se genera igual, pero no inventa calificaciones ni corresponde declarar una variante ganadora.

## Contrato JSON actual

El modelo debe devolver exclusivamente este contrato JSON base. La validación local implementada espera un objeto Python ya parseado con esta estructura:

```json
{
  "answer": "Texto no vacío",
  "confidence": 0.85,
  "actions": ["Acción 1", "Acción 2"]
}
```

Reglas de validación actuales:

- La raíz debe ser un diccionario.
- Deben existir exactamente las claves `answer`, `confidence` y `actions`.
- No se permiten claves faltantes ni adicionales.
- `answer` debe ser un string no vacío ni compuesto solo por espacios.
- `confidence` debe ser `int` o `float`.
- `confidence` no acepta `True` ni `False`.
- `confidence` debe estar entre `0` y `1`, inclusive.
- `actions` debe ser una lista.
- `actions` puede contener entre `0` y `3` elementos.
- Cada acción debe ser un string no vacío ni compuesto solo por espacios.
- Si alguna regla falla, se levanta `ValueError` con un mensaje claro.

## Salida enriquecida de la aplicación

El contrato anterior corresponde únicamente a la respuesta emitida por el modelo.

La aplicación valida primero ese contrato exacto y recién después agrega un objeto `metrics` a la salida final que imprime por terminal. De este modo, el contrato del modelo no se modifica y las métricas se calculan del lado de la aplicación.

Ejemplo de salida final enriquecida:

```json
{
  "answer": "Podés restablecer tu contraseña desde la pantalla de acceso. Si el problema sigue, necesitamos más datos para revisarlo.",
  "confidence": 0.91,
  "actions": [
    "Solicitar captura del mensaje de error si el restablecimiento falla"
  ],
  "metrics": {
    "requested_model": "gpt-4.1-mini",
    "response_model": "gpt-4.1-mini-2025-04-14",
    "prompt_variant": "few_shot",
    "prompt_tokens": 812,
    "cached_prompt_tokens": 640,
    "completion_tokens": 46,
    "total_tokens": 858,
    "latency_ms": 742.31,
    "estimated_cost_usd": 0.0002064,
    "finish_reason": "stop"
  }
}
```

`estimated_cost_usd` es una estimación local calculada a partir de los tokens reportados por la API. No representa un dato oficial de facturación ni reemplaza la información que pueda mostrar la cuenta de OpenAI.

## Métricas implementadas en esta etapa

Por cada consulta exitosa, la salida enriquecida incluye:

- `requested_model`
- `response_model`
- `prompt_variant`
- `prompt_tokens`
- `cached_prompt_tokens`
- `completion_tokens`
- `total_tokens`
- `latency_ms`
- `estimated_cost_usd`
- `finish_reason`

Los valores de tokens se obtienen directamente de `completion.usage`. La latencia se mide con `time.perf_counter()` alrededor de la llamada a la API, y `estimated_cost_usd` se calcula localmente a partir del modelo solicitado y de los precios configurados.

Precios usados para `gpt-4.1-mini`:

- Input: USD 0.40 por 1.000.000 de tokens.
- Cached input: USD 0.10 por 1.000.000 de tokens.
- Output: USD 1.60 por 1.000.000 de tokens.

Fecha de verificación: `2026-08-03`.
Fuente: documentación oficial de OpenAI para GPT-4.1 mini.

## Persistencia CSV local

Cada ejecución exitosa se registra automáticamente en:

`metrics/query_runs.csv`

`metrics/query_runs.csv` es un archivo local generado automáticamente y está ignorado por Git para evitar publicar consultas y respuestas por accidente.

El archivo se crea en la primera ejecución exitosa. A partir de ese momento, cada nueva consulta exitosa agrega exactamente una fila.

Columnas del CSV, en este orden:

- `timestamp_utc`
- `query`
- `answer`
- `confidence`
- `actions_json`
- `prompt_variant`
- `requested_model`
- `response_model`
- `prompt_tokens`
- `cached_prompt_tokens`
- `completion_tokens`
- `total_tokens`
- `latency_ms`
- `estimated_cost_usd`
- `finish_reason`

`actions_json` se guarda como JSON dentro de la celda, no como representación Python de lista.

No conviene ejecutar ni publicar consultas con datos personales, secretos o información sensible sin anonimizar.

## Observación real del 2026-08-03

Se realizó una única ejecución real con métricas habilitadas el `2026-08-03`.

Consulta observada:

`"Realicé una compra digital, pero no recibí el correo de confirmación. ¿Qué debo hacer?"`

Resultado observado:

- `requested_model`: `gpt-4.1-mini`
- `response_model`: `gpt-4.1-mini-2025-04-14`
- `prompt_variant`: `few_shot`
- `prompt_tokens`: `750`
- `cached_prompt_tokens`: `0`
- `completion_tokens`: `64`
- `total_tokens`: `814`
- `latency_ms`: `3903.69`
- `estimated_cost_usd`: `0.0004024`
- `finish_reason`: `stop`

Esta fue una única ejecución y no constituye un benchmark. La latencia puede variar entre corridas. Además, esta observación ocurrió antes de agregar el escritor CSV y, por lo tanto, no forma parte del archivo generado automáticamente.

## Tests

Los tests se ejecutan mediante:

```powershell
python -m pytest
```

## Integración continua

GitHub Actions ejecuta automáticamente la suite de tests en cada `push` a `main` y en cada `pull request` dirigido a `main`.

El workflow usa Python 3.12, corre `python -m pytest -p no:cacheprovider`, no realiza llamadas reales a OpenAI y ayuda a detectar regresiones antes de integrar cambios.

El proyecto cuenta con tests automatizados en `pytest` para el contrato JSON, la integración simulada con OpenAI, la extracción de métricas, el cálculo de costos, la persistencia CSV y el flujo de la CLI.

Actualmente se prueban:

- Respuestas válidas.
- Campos incorrectos o faltantes.
- Tipos y rangos inválidos.
- Textos vacíos o compuestos solo por espacios.
- Que el validador no modifique el objeto original.
- La llamada mínima al cliente de OpenAI sin usar la red.
- La extracción de métricas, latencia y tokens sin llamadas reales.
- El cálculo local de `estimated_cost_usd`.
- La persistencia CSV, incluyendo encabezado, filas, columnas y datos Unicode.
- La carga de `.env`, la selección de variante de prompt y la resolución del archivo correspondiente.
- El flujo principal de CLI con éxito, salida enriquecida y errores controlados.
- El dataset del experimento y el runner experimental sin usar la red.
- La preparación de `manual_evaluation.csv`, la validación de la rúbrica y la generación del reporte de análisis sin red.
- La guardia local heurística para entradas, salidas, redacción sensible y fallbacks compatibles con el contrato.

## Estructura actual del proyecto

```text
pi/
├── data/
│   └── experiment_cases.json
├── metrics/
│   └── query_runs.csv  # generado localmente e ignorado por Git
├── prompts/
│   ├── main_prompt.txt
│   └── zero_shot_prompt.txt
├── reports/
│   ├── manual_evaluation.csv
│   ├── prompt_comparison_report.md
│   ├── prompt_comparison_runs.csv
│   └── quality_rubric.md
├── src/
│   ├── analyze_experiment.py
│   ├── __init__.py
│   ├── contract_validator.py
│   ├── metrics.py
│   ├── openai_client.py
│   ├── prepare_manual_evaluation.py
│   ├── run_recorder.py
│   ├── run_experiment.py
│   ├── run_query.py
│   └── safety_guard.py
├── tests/
│   ├── test_experiment_analysis.py
│   ├── test_contract_validator.py
│   ├── test_metrics.py
│   ├── test_openai_client.py
│   ├── test_run_experiment.py
│   ├── test_run_recorder.py
│   ├── test_run_query.py
│   └── test_safety_guard.py
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

## Técnica de prompt engineering

La aplicación conservará un prompt zero-shot como línea base simple, rápida y de menor consumo.

La variante principal será un prompt few-shot, con instrucciones y ejemplos para mejorar la consistencia, el estilo y la adherencia al contrato JSON.

Más adelante se compararán ambas variantes considerando calidad de respuesta, tokens, latencia y costo.

El runner experimental permite comparar ambas variantes con tickets sintéticos reproducibles, pero todavía no corresponde informar resultados ni conclusiones definitivas.

## Seguridad

El proyecto ya cuenta con un núcleo local y completamente offline para evaluar entradas y salidas con heurísticas determinísticas. Más adelante podrá sumarse una moderación remota complementaria.

## Guardia local de seguridad

La guardia local de seguridad ya está integrada en `python -m src.run_query` y evalúa consultas de entrada antes de la llamada al modelo y salidas ya validadas antes de mostrarlas o persistirlas.

En esta etapa detecta intentos evidentes de prompt injection, redacta algunos datos sensibles frecuentes, marca afirmaciones no verificadas, bloquea promesas de seguimiento no soportadas y puede generar fallbacks compatibles con el contrato JSON `{answer, confidence, actions}`. Las entradas marcadas se redactan antes de enviarse y las respuestas bloqueadas se reemplazan por fallbacks seguros.

`python -m src.run_experiment` todavía no aplica esta guardia para conservar la comparación experimental existente. Sigue siendo una capa heurística, local y limitada, por lo que no garantiza seguridad completa y puede producir falsos positivos o falsos negativos. La moderación remota se incorporará en una etapa posterior.

## Limitaciones actuales

La aplicación ya registra ejecuciones exitosas en CSV, cuenta con un runner experimental reproducible, agregación estadística, evaluación manual de calidad y una guardia local heurística offline integrada en la CLI principal. Todavía faltan aplicar esa guardia al runner experimental y sumar una moderación remota complementaria.
