# Estimator CAG - Servicio de Estimacion de Software con IA

Servicio de estimacion de proyectos de software impulsado por IA, utilizando una arquitectura **Cache Augmented Generation (CAG)**.

Para levantarlo y probarlo paso a paso, consulta el [quickstart](docs/quickstart.md).

## Que es CAG y por que lo usamos

CAG (Cache Augmented Generation) es un patron de arquitectura donde el contexto relevante se inyecta directamente en el prompt del LLM como texto estatico. En esta fase del proyecto, las estimaciones de referencia se incluyen como ejemplos dentro del prompt del sistema, sin necesidad de una base de datos vectorial ni busqueda semantica.

Este enfoque es ideal para empezar porque:
- Es simple de implementar y depurar
- No requiere infraestructura adicional (ni embeddings, ni vector stores)
- Funciona bien cuando el volumen de contexto es manejable (pocos ejemplos)

En modulos posteriores del master, este servicio evolucionara a una arquitectura **RAG** (Retrieval Augmented Generation) con base de datos vectorial para manejar un volumen mayor de ejemplos.

## Requisitos previos

- **Docker** y **Docker Compose** instalados
- Una **API key** de OpenAI o Anthropic
- Python **NO** es necesario localmente — todo se ejecuta dentro del contenedor

## Inicio rapido con Docker (recomendado)

1. Clonar el repositorio y entrar al directorio:
   ```bash
   cd estimator
   ```

2. Copiar el archivo de variables de entorno y configurar las API keys:
   ```bash
   cp .env.example .env
   # Editar .env y poner tu API key real
   ```

3. Construir y levantar el servicio:
   ```bash
   docker compose up --build
   ```

4. El servicio estara disponible en `http://localhost:8000`

## Alternativa: ejecucion local sin Docker

```bash
uv sync
# Configurar .env con tus API keys
uv run uvicorn app.main:app --reload
```

## Probar el servicio

```bash
curl -X POST http://localhost:8000/api/v1/estimate \
  -H "Content-Type: application/json" \
  -d '{
    "transcription": "The client wants to build a mobile app for managing restaurant reservations. They need user registration, a restaurant search with filters by cuisine and location, a real-time reservation system with availability checking, push notifications for reservation confirmations and reminders, and an admin panel for restaurant owners to manage their listings and view analytics."
  }'
```

## Estructura del proyecto

```
estimator/
├── app/
│   ├── main.py            # Aplicacion FastAPI, health check, CORS
│   ├── config.py           # Configuracion con Pydantic Settings
│   ├── routers/
│   │   └── estimations.py  # Endpoint POST /api/v1/estimate
│   ├── services/
│   │   └── llm_service.py  # Logica de negocio, llamadas al LLM
│   ├── schemas/
│   │   └── estimation.py   # Modelos Pydantic (request/response)
│   └── context/
│       └── examples.py     # Ejemplos de estimacion (contexto CAG)
├── tests/
│   └── test_health.py      # Tests basicos
├── Dockerfile              # Build multi-stage con uv
├── docker-compose.yml      # Configuracion para desarrollo local
└── pyproject.toml          # Dependencias y configuracion
```

## Documentacion interactiva

Con el servicio corriendo, accede a la documentacion Swagger UI en:

- **Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc:** [http://localhost:8000/redoc](http://localhost:8000/redoc)

## Sesion 3 — LiteLLM, Redis cache, SSE y Streamlit

A partir de la Sesion 3 el servicio incorpora una capa de wrapper sobre el LLM que anade:

- **Fallback de proveedor** (LiteLLM Router) — si el modelo primario falla, se intenta el secundario
- **Cache exact-match** en Redis — la misma transcripcion no vuelve a pagar tokens
- **Streaming SSE** — endpoint `POST /api/v1/estimate/stream` que emite los tokens segun llegan
- **UI Streamlit** — chat que llama directamente al wrapper

### Arrancar la stack completa

```bash
cd estimator
docker compose up --build
# La API queda en http://localhost:8000 y Redis en redis://localhost:6379
```

### Probar el endpoint SSE

Demo HTML: abrir [http://localhost:8000/static/sse_demo.html](http://localhost:8000/static/sse_demo.html).

Desde CLI:
```bash
curl -N -X POST http://localhost:8000/api/v1/estimate/stream \
  -H 'Content-Type: application/json' \
  -d '{"transcription": "We need a small CRM with auth, contacts and roles. MVP six weeks."}'
```

El endpoint es para clientes externos (cualquier frontend que no sea Streamlit). Eventos:

| Evento | Datos |
|---|---|
| `token` | Fragmento de texto. Un fragmento con saltos de linea llega en varias lineas `data:`, que se unen con `\n` |
| `metrics` | JSON con `model`, `provider`, `usage`, `latency_ms` y `cache_hit` |
| `done` | `[DONE]`: la respuesta esta completa |
| `error` | Mensaje generico; sustituye a `metrics` y `done`. El detalle queda en el log del servidor |

Si la respuesta esta en cache, llega completa en un unico evento `token`. Al ser un `POST`, en el
navegador hay que leerlo con `fetch` (ver la demo HTML): `EventSource` solo admite `GET`.

### Verificar la cache

```bash
# La misma peticion dos veces — la segunda devuelve cache_hit: true
curl -s localhost:8000/api/v1/estimate -H 'Content-Type: application/json' \
  -d '{"transcription": "We need a small CRM with auth, contacts and roles. MVP six weeks."}' \
  | jq '{cache_hit, cost_usd}'

# Inspeccionar las claves en Redis
docker compose exec redis redis-cli KEYS 'estimation:*'
```

### Streamlit

Streamlit corre **fuera** de Docker y llama directamente al wrapper, sin pasar por la API.
Solo necesita el `.env` y, para la cache, Redis:

```bash
cd estimator
uv sync
docker compose up -d redis
uv run streamlit run streamlit_app.py
# Abrir http://localhost:8501
```

Con `REDIS_URL=redis://localhost:6379`, la UI y la API comparten la misma cache.

### Logging estructurado y observabilidad

Toda llamada al LLM, ya la responda el modelo primario, el de respaldo o la cache, deja
un evento `llm_call` en el log de structlog (`app/services/llm_wrapper.py`):

| Campo | Contenido |
|---|---|
| `outcome` | `success`, `cache_hit`, `error` o `cancelled` (el cliente dejo de leer el stream) |
| `route` | `primary`, `fallback`, `cache`, `override` (modelo pedido en la peticion) o `router` (si fallo) |
| `model`, `provider`, `requested_model`, `fallback_used` | Que modelo respondio y cual se pidio |
| `input_tokens`, `output_tokens`, `cost_usd` | Uso y coste; en un acierto de cache, coste 0 y `saved_cost_usd` |
| `latency_ms`, `finish_reason`, `cache_stored` | Tiempo de la llamada, motivo de fin y si se guardo en cache |
| `request_id`, `client`, `session_id`, `http_path` | Contexto de la peticion, vinculado con `structlog.contextvars` |

Si la llamada llega a un proveedor, antes se registra `llm_call_started` con el mismo `call_id`.

- **Salida**: consola legible en `development` y una linea JSON por evento en
  `staging`/`production`. `LOG_FORMAT=json|console` lo fuerza.
- **Contexto por peticion**: la API acepta o genera `X-Request-ID` y lo devuelve en la
  respuesta; Streamlit genera uno por mensaje y lo muestra en el panel lateral.
- **Exportadores** (`OBSERVABILITY_BACKENDS=langfuse,logfire`), en `app/observability.py`:
  - **Langfuse**: cada llamada se convierte en una *generation* con modelo, tokens, coste,
    latencia real y resultado, agrupada en un *trace* por `request_id`. Por defecto apunta
    a una instancia autoalojada en `http://localhost:3000`; desde el contenedor de la API,
    `docker-compose.yml` usa `http://host.docker.internal:3000`.
  - **Logfire**: recibe todos los eventos de structlog. Sin token, exporta por OTLP a
    `OTEL_EXPORTER_OTLP_ENDPOINT` (por ejemplo, un colector OpenTelemetry propio).
- **Privacidad**: la transcripcion y la estimacion solo se envian a los exportadores si
  `OBSERVABILITY_CAPTURE_CONTENT=true`, y nunca se escriben en el log.

Los pasos para levantar Langfuse autoalojado estan en el [quickstart](docs/quickstart.md#7-observabilidad-opcional).

---

> Este proyecto forma parte del **Master en AI Engineering** y servira como base para evolucionar hacia una arquitectura RAG con base de datos vectorial en modulos posteriores.
