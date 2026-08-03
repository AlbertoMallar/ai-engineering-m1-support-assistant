# Proyecto Integrador M1 — Asistente de soporte con IA

Aplicación desarrollada como Proyecto Integrador del Módulo 1 de AI Engineering.

El proyecto implementa una herramienta de línea de comandos que recibe una consulta o ticket de soporte al cliente y cuenta con una integración mínima con la API de OpenAI para devolver una respuesta estructurada en formato JSON.

En esta etapa ya está resuelto el flujo básico desde la terminal: cargar el prompt principal, enviar la consulta al modelo, validar la respuesta JSON y mostrarla de forma legible. De todos modos, en este entorno todavía no se ejecutó una llamada real con credenciales válidas.

En la etapa actual, el contrato de respuesta incluye:

- Una respuesta breve para el usuario.
- Una estimación de confianza.
- Acciones recomendadas.

El registro de métricas, el cálculo de costos y otras extensiones todavía están pendientes.

## Estado del proyecto

Proyecto en desarrollo.

Actualmente se encuentra implementada la integración mínima con OpenAI, la carga del prompt few-shot principal, la validación local del contrato JSON de respuesta y la ejecución desde CLI.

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
git clone URL_DEL_REPOSITORIO
cd NOMBRE_DEL_REPOSITORIO
```

La URL y el nombre definitivos se agregarán cuando el repositorio se publique en GitHub.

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

El comando carga `prompts/main_prompt.txt`, carga el archivo `.env` ubicado en la raíz del proyecto y obtiene `OPENAI_API_KEY` y `OPENAI_MODEL` desde el entorno o desde ese archivo. Luego realiza la llamada al modelo y valida localmente el JSON antes de imprimirlo.
Esta documentación describe la integración, pero no implica que en este repositorio ya se haya ejecutado una llamada real con credenciales válidas.

## Contrato JSON actual

La validación local implementada espera un objeto Python ya parseado con esta estructura:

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

## Tests

Los tests se ejecutan mediante:

```powershell
python -m pytest
```

La validación local del contrato JSON ya cuenta con tests automatizados en `pytest`.

Actualmente se prueban:

- Respuestas válidas.
- Campos incorrectos o faltantes.
- Tipos y rangos inválidos.
- Textos vacíos o compuestos solo por espacios.
- Que el validador no modifique el objeto original.
- La llamada mínima al cliente de OpenAI sin usar la red.
- La carga de `.env` y del prompt principal.
- El flujo principal de CLI con éxito y errores controlados.

## Estructura actual del proyecto

```text
pi/
├── metrics/
├── prompts/
│   ├── main_prompt.txt
│   └── zero_shot_prompt.txt
├── reports/
├── src/
│   ├── __init__.py
│   ├── contract_validator.py
│   ├── openai_client.py
│   └── run_query.py
├── tests/
│   ├── test_contract_validator.py
│   ├── test_openai_client.py
│   └── test_run_query.py
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

## Técnica de prompt engineering

La aplicación conservará un prompt zero-shot como línea base simple, rápida y de menor consumo.

La variante principal será un prompt few-shot, con instrucciones y ejemplos para mejorar la consistencia, el estilo y la adherencia al contrato JSON.

Más adelante se compararán ambas variantes considerando calidad de respuesta, tokens, latencia y costo.

Esas ejecuciones comparativas todavía no fueron realizadas, por lo que no corresponde informar resultados ni conclusiones definitivas en esta etapa.

## Métricas previstas

Por cada consulta se registrarán:

- Tokens de entrada.
- Tokens de salida.
- Tokens totales.
- Latencia en milisegundos.
- Costo estimado en dólares.

## Seguridad

El proyecto podrá incorporar posteriormente un mecanismo opcional de moderación o fallback para entradas adversariales.

## Limitaciones actuales

La aplicación no registra métricas, no calcula costos, no exporta CSV, no compara prompts automáticamente y todavía no incorpora moderación ni mecanismos adicionales de seguridad. Estas funcionalidades se incorporarán durante las siguientes etapas del desarrollo.
