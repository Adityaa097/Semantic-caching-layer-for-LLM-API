# ⚡ Semantic Cache for LLM Applications

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Qdrant-Vector%20Search-DC244C?logo=qdrant&logoColor=white" alt="Qdrant" />
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white" alt="Docker Compose" />
  <img src="https://img.shields.io/badge/Tests-Pytest-0A9EDC?logo=pytest&logoColor=white" alt="Pytest" />
</p>

**A practical way to make repeat LLM requests faster and less expensive.**

## 🌐 Live demo

👉 **[Open the live demo](https://semantic-caching-layer-for-llm-api.onrender.com)**

When an AI application gets the same question again, it usually sends another request to the model—even if it has already answered a very similar question. That means another API call, more waiting, and potentially another charge.

This project adds a caching layer between an application and its language model. It looks for a previous question with a similar meaning and reuses the earlier answer when the match is safe enough. If it cannot find a reliable match, it sends the request to the model as usual.

The aim is simple: **avoid unnecessary model calls without casually trading answer quality for speed.**

> ### 💬 A quick example
>
> **First request:** “How do I reset my password?”
>
> The request goes to the model. The response is returned and saved in the cache.
>
> **Later request:** “I forgot my password. How can I change it?”
>
> The service checks whether the new question is close enough to the earlier one. If the similarity and safety checks pass, it returns the saved response. Otherwise, it calls the model.

This is middleware, not a chatbot. An existing application can use it as an OpenAI-compatible endpoint by pointing its client to this service.

<p align="center">
  <strong>🧠 Meaning-based matching</strong> &nbsp;·&nbsp;
  <strong>⚡ Faster repeat requests</strong> &nbsp;·&nbsp;
  <strong>💸 Fewer avoidable model calls</strong>
</p>

## 📌 Why build this?

LLM-powered features are useful, but every request has a cost: model usage, response time, and infrastructure. In many applications, a portion of incoming questions are repeated or only slightly reworded.

For example:

| Use case | Questions that may repeat | Why caching can help |
|---|---|---|
| 🎧 Customer support | “How do I reset my password?” | Common support questions may not need another model call |
| 🏢 Internal company assistant | “How many days of leave do I get?” | Employees often ask about the same policies |
| 🎓 Student help desk | “Where can I check my attendance?” | Frequently asked portal questions can be answered faster |
| 🛒 E-commerce support | “What is your return policy?” | Repeated policy questions can create unnecessary API traffic |

Caching is not useful for every request. A question about today's weather, a live order status, or a tool call needs fresh information. This project is designed to bypass caching for request types that should not reuse an old answer.

The actual savings depend on how often requests repeat, the model being used, embedding costs, and the amount of infrastructure required to run the cache. Those numbers should be measured with a representative workload.

## ✨ What it currently does

- 🔌 **OpenAI-compatible API:** Provides a chat-completions endpoint that can be used by compatible clients.
- 🌐 **Hosted demo:** Try the deployed application using the live demo link near the top of this README.
- 🧠 **Semantic search:** Uses embeddings and Qdrant to find questions with similar meaning, even when the wording is different.
- 🛡️ **Matching safeguards:** Checks for potentially important differences, such as changed numbers or negation, before reusing an answer.
- 🔒 **Context separation:** Keeps cache entries separate across models, system prompts, and relevant settings.
- ⏳ **Response expiry:** Gives cached answers a limited lifetime. The current setup uses a shorter expiry for time-related questions and a longer default for other requests.
- 🎚️ **Threshold evaluation:** Includes a script to help assess how strict the similarity threshold should be.
- 👎 **Feedback-aware tuning:** Negative feedback can make matching more conservative.
- 🌊 **Streaming:** Supports streaming on the application endpoint where the selected provider and request path support it.
- 🔀 **Model options:** Includes integrations for Ollama, OpenAI, and Claude, plus a demo mode, as supported by the project configuration.
- 📊 **Dashboard:** Shows cache activity, response speed, and estimated savings.
- 📈 **Monitoring:** Includes Prometheus and Grafana configuration.
- 🔑 **Basic access protection:** Supports password protection for shared access.

## 🏗️ How a request moves through the system

```mermaid
flowchart TD
    A[Client application] --> B[FastAPI service]
    B --> C[Check request and context]
    C --> D{Can this request be cached?}
    D -- No --> H[Call configured LLM]
    D -- Yes --> E[Create query embedding]
    E --> F[Search Qdrant]
    F --> G{Good match and safety checks pass?}
    G -- Yes --> I[Return cached answer]
    G -- No --> H
    H --> J[Return model response]
    J --> K[Save eligible response]
    I --> L[Record request metrics]
    K --> L
    L --> M[Dashboard and monitoring]
```

### 🔄 In plain English

1. An application sends a chat request to the FastAPI service.
2. The service checks whether the request is suitable for caching. Requests that need live information, use tools, or contain unsupported content bypass the cache.
3. For an eligible request, the service creates an embedding and searches Qdrant for similar questions.
4. Before using a stored answer, it checks the similarity score and applies the project's safety rules.
5. If the match is acceptable, the cached answer is returned. If not, the request is sent to the configured model provider.
6. Eligible model responses are saved so they can be considered for future requests.
7. The service records request information for the dashboard and monitoring tools.

## 🧰 Technology used

| Part | Technology | What it is used for |
|---|---|---|
| 🐍 Application language | Python 3.11+ | Main application logic |
| 🚀 API | FastAPI, Uvicorn | Receiving and handling requests |
| 🌐 HTTP communication | HTTPX | Calling model providers |
| 🧭 Vector search | Qdrant | Finding semantically similar questions |
| 🔢 Embeddings | `nomic-embed-text` (Ollama) or `text-embedding-3-small` (OpenAI) | Representing text as vectors |
| 🤖 Model providers | Ollama, OpenAI, Claude integrations | Generating answers on cache misses |
| 🗄️ Request records | SQLite | Storing request and usage information |
| 🖥️ Dashboard | HTML, CSS, JavaScript | Displaying cache and performance data |
| 📈 Monitoring | Prometheus, Grafana | Collecting and viewing metrics |
| 📦 Local deployment | Docker Compose | Running the application and monitoring services |
| ✅ Tests | Pytest | Checking application behaviour |

## 🚀 Run it locally

### 📋 Before you start

You will need:

- Python 3.11 or newer
- Git
- Ollama for the local-model setup, or credentials for a supported hosted provider
- Docker Desktop if you want to run the optional monitoring stack

### 1. Clone the repository

Replace the URL and folder name with your own repository details.

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

### 2. Set up Ollama (optional)

If you are using the local Ollama setup, install Ollama and download the models used by the project:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

### 3. Create your environment file

```bash
cp .env.example .env
```

For a local Ollama setup, the values may look like this:

```ini
EMBEDDINGS=ollama
DEFAULT_MODEL=llama3.2
APP_PASSWORD=replace-with-a-strong-password
```

Use `.env.example` as the source of truth for the environment variables supported by your version of the project. Keep API keys and passwords out of Git. The `.env` file should remain untracked.

If you do not have a model configured, you can use the demo settings provided by the project. Demo mode is useful for checking the application flow, but its simulated answers should not be used to judge model quality, real latency, or cost savings.

### 4. Start the service

```bash
bash start.sh
```

On the first run, the startup script creates a virtual environment and installs the required packages. When the service is ready, open:

```text
http://localhost:8000
```

Sign in using the application password you configured.

### 5. Check the cache threshold

A high similarity score does not always mean two questions can safely share the same answer. For example, “Can I take 2 tablets?” and “Can I take 4 tablets?” may look similar in meaning but are not interchangeable.

Run the threshold evaluation script:

```bash
source .venv/bin/activate
python scripts/eval_threshold.py
```

Use the results to choose a threshold. It is better to miss a possible cache hit than to return an answer that does not fit the new question. If the evaluation data is too small to give confidence, keep the threshold conservative and test with more examples.

### 6. Start monitoring (optional)

If you want to run the monitoring stack, make sure Docker Desktop is running and follow the project's Compose setup:

```bash
docker compose up --build
```

The default local addresses are:

- 🌐 Application: `http://localhost:8000`
- 📊 Grafana: `http://localhost:3000`
- 📈 Prometheus: `http://localhost:9090`

Check your `docker-compose.yml` for the actual service names, ports, and credentials.

## 🔌 API reference

The main endpoint uses the OpenAI chat-completions request format.

| Method | Endpoint | What it does |
|---|---|---|
| `POST` | `/v1/chat/completions` | Sends a chat request |
| `GET` | `/api/stats` | Returns cache and estimated-savings statistics |
| `GET` / `DELETE` | `/api/entries` | Lists or deletes cached entries |
| `GET` | `/api/tuner` | Compares threshold settings |
| `GET` | `/api/near-misses` | Shows requests that were close to a cache match |
| `GET` | `/metrics` | Exposes Prometheus metrics |

### 🐍 Example: connect using the OpenAI Python SDK

Install the SDK:

```bash
pip install openai
```

Then point it to the middleware instead of directly to the model provider:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="your-app-password",
)

response = client.chat.completions.create(
    model="llama3.2",
    messages=[
        {"role": "user", "content": "What is Python?"}
    ],
)

print(response.choices[0].message.content)
```

Use a model name and credentials supported by your configured provider. This example is intended for local development. Before exposing the service publicly, add appropriate authentication, HTTPS, secret management, and other deployment protections.

## 📁 Project structure

```text
.
├── app/
│   ├── main.py           # API routes, cache flow, and access handling
│   ├── policies.py       # Cache eligibility and safety rules
│   ├── store.py          # Vector store and request logging
│   ├── providers.py      # Model provider integrations
│   ├── embeddings.py     # Embedding generation
│   ├── config.py         # Application settings
│   └── static/
│       └── index.html    # Dashboard interface
├── scripts/              # Threshold evaluation and load testing
├── tests/                # Automated tests
├── monitoring/           # Prometheus and Grafana configuration
├── docker-compose.yml
└── start.sh
```

## 🧪 Tests and performance checks

Run the automated test suite:

```bash
source .venv/bin/activate
python -m pytest
```

You can also run the included load-test script against a running local instance:

```bash
python scripts/loadtest.py --requests 200 --model demo
```

A note about this test: it repeats a small set of questions, so it is useful for checking the request flow but does not represent a realistic production workload. When run in demo mode, it also does not measure real model response times or actual provider charges. Treat its output as a development check, not a performance claim.

### 📊 What should be measured?

To understand whether the cache is actually helping, compare it with a direct-to-model baseline. Use the same provider, model, and request set for both runs, and document the test setup.

Useful measurements include:

- **Cache hit rate:** How many eligible requests were answered from the cache?
- **False-hit rate:** How often did the cache return an answer that was not appropriate for the new question? This is just as important as hit rate.
- **Response time:** Compare median and p95 latency for cache hits, cache misses, and direct model calls.
- **Estimated cost difference:** Include model calls, embedding usage, and the infrastructure needed to run the cache.
- **Throughput:** Measure how many requests the service handles per second under a clearly described test setup.
- **Freshness:** Check whether expiry rules prevent old answers from being reused.

A useful evaluation set should include paraphrased questions, negations, changed numbers and dates, different names or entities, context-dependent questions, and requests that need live information. Keep the test cases and results so another person can repeat the evaluation.

## 🔐 Security and current limitations

This project is an engineering prototype. It explores a useful approach to LLM cost and latency, but it should not be presented as production-ready until the security, scale, and reliability gaps below have been addressed.

- **Prompt privacy:** Prompts are currently logged in plain text. Do not send personal, confidential, or regulated information through the current setup.
- **Tenant isolation:** The current deployment is designed as a single-server project. Supporting multiple companies or customers safely will require stronger tenant-aware access controls and cache separation.
- **Incorrect matches:** Similarity search can still select an unsuitable answer. Thresholds and safety checks lower the risk, but they cannot guarantee correctness.
- **Expiry rules:** Request type and expiry behaviour currently rely on keyword-based rules, which can misclassify some questions.
- **Scale and availability:** Heavy traffic, distributed deployment, and high availability have not been validated.
- **Access protection:** Password protection is a basic safeguard, not a complete enterprise authentication system. A public deployment needs HTTPS, secure secret handling, rate limiting, and stronger identity controls.
- **Savings figures:** Dashboard savings are estimates. They should be checked against actual provider usage and infrastructure costs.

## 🛣️ Next steps

These are the improvements that would move the project closer to something an engineering team could confidently test:

1. **Test answer correctness:** Build a labelled dataset and report false-hit rate, not just cache hit rate.
2. **Add tenant-aware caching:** Make sure one customer cannot receive another customer's cached response.
3. **Protect user data:** Add redaction, retention controls, and clearer rules for what gets logged.
4. **Improve expiry decisions:** Move beyond keyword-only rules for identifying requests that need fresh information.
5. **Improve observability:** Add structured logs, traces, and separate metrics for cache hits, misses, and provider calls.
6. **Harden the API:** Add rate limiting, stronger authentication, health checks, and safer secret management.
7. **Handle provider failures:** Add sensible timeouts, retries, and circuit-breaker behaviour.
8. **Publish repeatable benchmarks:** Compare the service with direct model calls using a realistic and documented request set.

## 🎯 What this project demonstrates

The project brings together several areas that matter when building AI-backed products:

- 🐍 **Backend development:** Building and exposing an API with Python and FastAPI.
- 🧠 **LLM integration:** Working with model providers and embedding models.
- 🧭 **Vector search:** Using Qdrant to retrieve semantically similar requests.
- ⚙️ **System design:** Making decisions about caching, expiry, request routing, and failure paths.
- 🧪 **Testing and evaluation:** Checking whether a cache hit is useful and safe, not simply whether two strings look similar.
- 📈 **Observability:** Tracking service behaviour with metrics and dashboards.
- 📦 **Deployment basics:** Running the service and supporting tools with Docker Compose.

## 🤝 Feedback and contributions

I built this project to understand a practical problem that comes up when applications rely on LLM APIs: repeated requests can waste time and resources. I’m continuing to improve the matching logic, evaluation process, and operational safeguards.

If you try it, feedback on incorrect matches, setup issues, or ways to make the service more reliable is welcome. Bug reports and pull requests are appreciated.

---

> **A note on results:** No cost-reduction percentage, latency improvement, or production-readiness claim is made here. Those claims should only be added after testing against a documented baseline and publishing the conditions under which the results were measured.
