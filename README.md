# Proyecto Integrador M1 — Asistente de soporte con IA

Aplicación desarrollada como Proyecto Integrador del Módulo 1 de AI Engineering.

El proyecto implementará una herramienta de línea de comandos que recibirá una consulta o ticket de soporte al cliente y, en etapas posteriores, utilizará la API de OpenAI para devolver una respuesta estructurada en formato JSON.

En la etapa actual, el contrato de respuesta incluye:

- Una respuesta breve para el usuario.
- Una estimación de confianza.
- Acciones recomendadas.

La integración con OpenAI y el registro de métricas todavía están pendientes.

## Estado del proyecto

Proyecto en desarrollo.

Actualmente se encuentra configurado el entorno inicial de Python, las dependencias, la estructura del repositorio y la validación local del contrato JSON de respuesta.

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
OPENAI_MODEL=modelo_elegido
```

El archivo `.env` contiene información privada y no debe subirse al repositorio.

Esta configuración queda preparada para futuras etapas. La validación local del contrato JSON no realiza llamadas a OpenAI.

## Ejecución

La aplicación todavía se encuentra en desarrollo.

El comando definitivo de ejecución se agregará cuando esté implementado `src/run_query.py`.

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

## Estructura actual del proyecto

```text
pi/
├── metrics/
├── prompts/
├── reports/
├── src/
│   ├── __init__.py
│   └── contract_validator.py
├── tests/
│   └── test_contract_validator.py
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

La aplicación todavía no realiza llamadas a la API de OpenAI, no registra métricas y todavía no incluye `src/run_query.py`. Estas funcionalidades se incorporarán durante las siguientes etapas del desarrollo.
