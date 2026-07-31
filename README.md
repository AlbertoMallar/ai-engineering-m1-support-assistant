# Proyecto Integrador M1 — Asistente de soporte con IA

Aplicación desarrollada como Proyecto Integrador del Módulo 1 de AI Engineering.

El proyecto implementará una herramienta de línea de comandos que recibirá una consulta o ticket de soporte al cliente y utilizará la API de OpenAI para devolver una respuesta estructurada en formato JSON.

La respuesta incluirá:

- Una respuesta breve para el usuario.
- Una estimación de confianza.
- Acciones recomendadas.
- Métricas de tokens, latencia y costo estimado.

## Estado del proyecto

Proyecto en desarrollo.

Actualmente se encuentra configurado el entorno inicial de Python, las dependencias y la estructura del repositorio.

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
- Una API key válida de OpenAI.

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

## Ejecución

La aplicación todavía se encuentra en desarrollo.

El comando definitivo de ejecución se agregará cuando esté implementado `src/run_query.py`.

## Tests

Los tests se ejecutarán mediante:

```powershell
python -m pytest
```

Los primeros tests se agregarán durante la implementación del contrato JSON.

## Estructura prevista

```text
pi/
├── metrics/
├── prompts/
├── reports/
├── src/
├── tests/
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

## Técnica de prompt engineering

La aplicación utilizará few-shot prompting.

El prompt incluirá instrucciones y ejemplos para enseñar al modelo a responder respetando un contrato JSON estable.

La técnica y sus decisiones de diseño se documentarán en el informe final.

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

La aplicación todavía no realiza llamadas a la API ni genera respuestas. Estas funcionalidades se incorporarán durante las siguientes etapas del desarrollo.