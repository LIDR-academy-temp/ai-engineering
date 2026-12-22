# Quickstart

Cómo levantar el estimador en local, probarlo y comprobar que la caché y el streaming funcionan.

## Requisitos

- [uv](https://docs.astral.sh/uv/getting-started/installation/), que instala también Python 3.11 si hace falta.
- Docker, para Redis. Sin Redis la aplicación funciona, pero sin caché.
- Una API key de Anthropic o de OpenAI.

Todos los comandos se ejecutan desde la carpeta `estimator/`.

## 1. Instalar

```bash
cd estimator
uv sync
cp .env.example .env
```

## 2. Configurar el `.env`

Basta con una clave. Por ejemplo, solo con Anthropic:

```env
ANTHROPIC_API_KEY=tu-clave
PRIMARY_MODEL=claude-haiku-4-5
FALLBACK_MODEL=claude-haiku-5-5
REDIS_URL=redis://localhost:6379
```

`FALLBACK_MODEL` solo se usa si falla `PRIMARY_MODEL`. Si tienes las dos claves, elige un modelo de cada proveedor: así el respaldo también cubre la caída de uno de ellos.

El `.env` no se sube a git. Después de cambiarlo, reinicia la interfaz y la API.

## 3. Levantar la interfaz

```bash
docker compose up -d redis
uv run streamlit run streamlit_app.py
```

Abre <http://localhost:8501>.

## 4. Probar la interfaz

1. Pega una transcripción de al menos 50 caracteres. Tienes dos de ejemplo en `app/fixtures/`.
2. La estimación debe aparecer poco a poco.
3. El panel lateral muestra el modelo, los tokens y el tiempo de respuesta, además del system prompt y los ejemplos que usa.
4. Pega **la misma transcripción** otra vez. La respuesta llega completa al instante, y el panel indica "Served from cache".

Cada transcripción nueva hace una llamada de pago al proveedor. Las repetidas salen de la caché durante 24 horas.

## 5. Probar la API (opcional)

La interfaz no necesita la API. Es para otros clientes que quieran recibir las estimaciones en streaming.

```bash
uv run uvicorn app.main:app --reload
```

- Demo del streaming en el navegador: <http://localhost:8000/static/sse_demo.html>
- Documentación interactiva: <http://localhost:8000/docs>
- Desde una terminal Bash:

```bash
curl -N -X POST http://localhost:8000/api/v1/estimate/stream \
  -H 'Content-Type: application/json' \
  -d '{"transcription": "We need a small CRM with auth, contacts and roles. MVP six weeks."}'
```

Verás varios eventos `token`, uno `metrics` y, al final, `done`. El [README](../README.md#probar-el-endpoint-sse) describe cada evento.

Para ejecutar la API y Redis en contenedores, usa `docker compose up --build` en lugar de `uvicorn`. La interfaz se sigue ejecutando fuera de Docker.

La API no tiene autenticación: no la expongas en internet tal como está.

## 6. Ver los logs

Cada llamada al LLM deja un evento `llm_call` en la terminal de la interfaz o de la API, con el modelo, los tokens, el coste, la latencia y el resultado (`success`, `cache_hit`, `error` o `cancelled`). El panel lateral muestra el `request_id` del último mensaje, para buscarlo en los logs.

Para ver una línea JSON por evento, como en producción:

```env
LOG_FORMAT=json
```

En la API puedes enviar tu propio identificador, que se devuelve en la respuesta y aparece en todos sus eventos:

```bash
curl -N -X POST http://localhost:8000/api/v1/estimate/stream \
  -H 'Content-Type: application/json' -H 'X-Request-ID: prueba-1' \
  -d '{"transcription": "We need a small CRM with auth, contacts and roles. MVP six weeks."}'
```

## 7. Observabilidad (opcional)

### Langfuse autoalojado con Docker

1. Levanta Langfuse con su `docker compose` oficial, en otra carpeta:

   ```bash
   git clone https://github.com/langfuse/langfuse.git
   cd langfuse
   docker compose up -d
   ```

2. Abre <http://localhost:3000>, crea una cuenta, una organización y un proyecto, y copia sus claves.
3. Añádelas al `.env` y reinicia la interfaz o la API:

   ```env
   OBSERVABILITY_BACKENDS=langfuse
   LANGFUSE_PUBLIC_KEY=pk-lf-...
   LANGFUSE_SECRET_KEY=sk-lf-...
   LANGFUSE_HOST=http://localhost:3000
   ```

Cada estimación aparece como un trace con una generation: modelo, tokens, coste, latencia y si respondió el primario, el respaldo o la caché. Si la API corre con `docker compose up`, ya apunta a `http://host.docker.internal:3000`.

Para usar Langfuse Cloud, cambia `LANGFUSE_HOST` por `https://cloud.langfuse.com`.

### Logfire

```env
OBSERVABILITY_BACKENDS=logfire
LOGFIRE_TOKEN=tu-token
```

Sin token, `OTEL_EXPORTER_OTLP_ENDPOINT` envía los mismos eventos a cualquier destino OTLP, como un colector OpenTelemetry propio. Puedes activar ambos: `OBSERVABILITY_BACKENDS=langfuse,logfire`.

La transcripción y la estimación no se envían salvo que pongas `OBSERVABILITY_CAPTURE_CONTENT=true`.

## 8. Ejecutar los tests

```bash
uv run pytest
```

Usan un LLM y un Redis simulados, así que no tienen coste. El `.env` debe tener alguna clave, aunque no sea válida.

## Parar

Detén la interfaz y la API con `Ctrl+C`, y los contenedores con:

```bash
docker compose down
```

## Si algo falla

| Síntoma | Qué hacer |
|---|---|
| "The estimator is not configured" | Falta la clave en el `.env`, o no corresponde a los modelos elegidos |
| "The estimation failed (AuthenticationError)" | La clave no es válida |
| La misma transcripción no sale de la caché | Comprueba que Redis está en marcha (`docker compose ps`) y que `REDIS_URL` usa `localhost` |
| No aparece nada en Langfuse | Revisa que `OBSERVABILITY_BACKENDS` incluye `langfuse`, las claves y `LANGFUSE_HOST`. Al arrancar se avisa en la terminal si falta algo |
| `uv sync` falla con un error de certificado | Un antivirus o proxy inspecciona el tráfico HTTPS. Usa `uv sync --native-tls` |

## Evolución del proyecto

Una imagen por ejercicio. En verde, lo añadido o corregido; en blanco, lo que ya venía en la rama `session_3`.

1. [Interfaz de chat en Streamlit](01-chat-streamlit.png)
2. [LiteLLM como capa de abstracción](02-litellm.png)
3. [Caché exact match en Redis](03-cache-redis.png)
4. [Streaming en el wrapper y endpoint SSE](04-streaming-sse.png)
5. [Logging estructurado y observabilidad](05-observabilidad.png)
