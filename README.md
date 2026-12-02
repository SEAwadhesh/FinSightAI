# FinSight AI — Compliance-Aware Financial Research Copilot

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Vector Database](https://img.shields.io/badge/VectorDB-ChromaDB-orange.svg)](https://www.trychroma.com/)
[![LLM](https://img.shields.io/badge/LLM-Ollama%20%7C%20Groq-purple.svg)](https://ollama.com/)
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED.svg)](https://www.docker.com/)
[![Kubernetes](https://img.shields.io/badge/Orchestration-Kubernetes-326CE5.svg)](https://kubernetes.io/)
[![CI](https://github.com/SEAwadhesh/FinSight-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/SEAwadhesh/FinSight-AI/actions/workflows/ci.yml)

**FinSight AI** is a compliance-aware financial research copilot built using Retrieval-Augmented Generation (RAG). It helps users explore financial reports, regulatory circulars, and institutional documents through natural-language questions, providing source-grounded answers and citations.

The project demonstrates practical GenAI engineering across document ingestion, hybrid retrieval, model routing, response validation, evaluation, API development, containerization, Kubernetes deployment, and observability.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Key Features](#2-key-features)
3. [System Architecture](#3-system-architecture)
4. [Technology Stack](#4-technology-stack)
5. [Project Structure](#5-project-structure)
6. [Getting Started](#6-getting-started)
7. [API Overview](#7-api-overview)
8. [RAG Pipeline](#8-rag-pipeline)
9. [Security and Guardrails](#9-security-and-guardrails)
10. [Evaluation](#10-evaluation)
11. [Docker Deployment](#11-docker-deployment)
12. [Kubernetes Deployment](#12-kubernetes-deployment)
13. [CI/CD](#13-cicd-and-code-quality)
14. [Monitoring and Observability](#14-monitoring-and-observability)
15. [Implementation Status](#15-implementation-status)
16. [Engineering Decisions and Learnings](#16-engineering-decisions-and-learnings)
17. [Sample Data](#17-sample-data)
18. [Future Enhancements](#18-future-enhancements)
19. [Troubleshooting](#19-troubleshooting)
20. [Screenshots](#20-screenshots)
21. [License](#21-license)

---

## 1. Problem Statement

Financial analysts and banking professionals work with large volumes of documents, including:

- Annual reports and quarterly financial statements
- Regulatory circulars and compliance guidelines
- Investor presentations
- Risk disclosures and policy documents

Finding relevant information across these documents manually is time-consuming.

General-purpose Large Language Models (LLMs) also introduce risks such as hallucinations, unsupported answers, and incorrect interpretation of financial information.

FinSight AI addresses these challenges through a document-grounded RAG architecture.

### Objectives

- Allow users to ask natural-language questions about financial documents.
- Retrieve relevant information using semantic and keyword-based search.
- Generate answers grounded in retrieved document content.
- Provide source citations to support generated answers.
- Apply guardrails for safer financial document interactions.
- Evaluate retrieval and answer quality using a golden evaluation dataset.
- Support local and hosted LLM providers.
- Package and deploy application components using Docker and Kubernetes.

---

## 2. Key Features

| Feature                  | Description                                                     |
| ------------------------ | --------------------------------------------------------------- |
| Document ingestion       | Load and process financial documents                            |
| Structure-aware chunking | Split documents into manageable chunks while retaining metadata |
| Semantic retrieval       | Retrieve relevant content using vector embeddings               |
| BM25 retrieval           | Retrieve content using keyword-based search                     |
| Hybrid retrieval         | Combine dense and sparse retrieval results                      |
| Reciprocal Rank Fusion   | Merge ranked retrieval results                                  |
| Optional reranking       | Improve relevance using a cross-encoder                         |
| Model routing            | Route questions to different LLM providers based on complexity  |
| Grounded generation      | Generate answers using retrieved document context               |
| Source citations         | Provide references to supporting document content               |
| Input guardrails         | Detect potentially unsafe or malicious input                    |
| PII masking              | Reduce exposure of personally identifiable information          |
| Output validation        | Apply checks to generated responses                             |
| Semantic caching         | Reuse eligible responses for similar questions                  |
| Financial analysis       | Support financial information extraction and analysis workflows |
| Evaluation               | Measure retrieval and answer quality using a golden dataset     |
| REST API                 | Expose functionality through FastAPI                            |
| Monitoring               | Provide application metrics for observability                   |
| Containerization         | Package services using Docker                                   |
| Orchestration            | Deploy application components using Kubernetes                  |

Feature availability can depend on the selected configuration and optional dependencies.

---

## 3. System Architecture

FinSight AI follows a modular architecture with a Streamlit frontend, FastAPI backend, RAG engine, retrieval components, model providers, and supporting infrastructure.

### 3.1 High-level architecture

```mermaid
flowchart TB
    USER[User]

    subgraph FRONTEND["Presentation Layer"]
        UI[Streamlit UI]
    end

    subgraph BACKEND["Application Layer"]
        API[FastAPI Backend]
        AUTH[API Authentication]
        ENGINE[RAG Query Engine]
    end

    subgraph RAG["RAG Pipeline"]
        GUARD[Input Guardrails]
        MASK[PII Masking]
        CACHE[Semantic Cache]
        RETRIEVAL[Hybrid Retrieval]
        RRF[Reciprocal Rank Fusion]
        RERANK[Optional Reranker]
        ROUTER[Model Router]
        GENERATE[Grounded Answer Generation]
        OUTPUT[Output Guardrails]
    end

    subgraph STORAGE["Data Layer"]
        CHROMA[(ChromaDB)]
        BM25[(BM25 Index)]
        SQLITE[(SQLite Cache)]
        DOCS[(Source Documents)]
    end

    subgraph MODELS["Model Providers"]
        OLLAMA[Ollama]
        GROQ[Groq API]
        EMBED[nomic-embed-text]
    end

    USER --> UI
    UI --> API
    API --> AUTH
    AUTH --> ENGINE

    ENGINE --> GUARD
    GUARD --> MASK
    MASK --> CACHE
    CACHE --> RETRIEVAL

    RETRIEVAL --> CHROMA
    RETRIEVAL --> BM25
    RETRIEVAL --> RRF

    RRF --> RERANK
    RERANK --> ROUTER

    ROUTER --> OLLAMA
    ROUTER --> GROQ
    ROUTER --> GENERATE

    EMBED --> CHROMA
    DOCS --> CHROMA
    DOCS --> BM25

    CACHE --> SQLITE

    GENERATE --> OUTPUT
    OUTPUT --> API
    API --> UI
```

### 3.2 Document ingestion workflow

```mermaid
flowchart TD
    A[Source Documents] --> B[Document Loading]
    B --> C[Text Extraction]
    C --> D[Metadata Extraction]
    D --> E[Document Chunking]
    E --> F[Embedding Generation]
    F --> G[(ChromaDB)]
    E --> H[BM25 Index]
```

### 3.3 Query workflow

```mermaid
sequenceDiagram
    participant U as User
    participant UI as Streamlit
    participant API as FastAPI
    participant E as RAG Engine
    participant R as Retriever
    participant M as Model Provider

    U->>UI: Ask financial question
    UI->>API: Submit query
    API->>E: Process query

    E->>E: Input guardrails and PII checks
    E->>E: Semantic cache lookup

    alt Cache hit
        E-->>API: Cached response
    else Cache miss
        E->>R: Hybrid retrieval
        R->>R: Dense + BM25 retrieval
        R->>R: Rank fusion and optional reranking
        R-->>E: Relevant document chunks

        E->>M: Generate grounded response
        M-->>E: Generated answer

        E->>E: Output validation
        E->>E: Cache eligible response
        E-->>API: Answer with citations
    end

    API-->>UI: Response
    UI-->>U: Display answer and sources
```

---

## 4. Technology Stack

| Layer                | Technology                            |
| -------------------- | ------------------------------------- |
| Programming language | Python 3.12                           |
| Frontend             | Streamlit                             |
| Backend              | FastAPI                               |
| API server           | Uvicorn                               |
| Vector database      | ChromaDB                              |
| Sparse retrieval     | BM25                                  |
| Embeddings           | Nomic Embed Text                      |
| Local LLM inference  | Ollama                                |
| Hosted LLM inference | Groq                                  |
| Reranking            | Sentence Transformers (optional)      |
| Cache                | SQLite                                |
| Evaluation           | Custom golden-set evaluation pipeline |
| Containerization     | Docker                                |
| Orchestration        | Kubernetes                            |
| Local Kubernetes     | Minikube                              |
| CI/CD                | GitHub Actions                        |
| Monitoring           | Prometheus and Grafana                |

### 4.1 Model configuration

The latest evaluated configuration uses a hybrid local and hosted inference setup.

| Component       | Provider | Model                       |
| --------------- | -------- | --------------------------- |
| Small model     | Ollama   | `llama3.2:1b`               |
| Strong model    | Groq     | `openai/gpt-oss-120b`       |
| Embedding model | Ollama   | `nomic-embed-text`          |
| Reranker        | Disabled | Not used in v0.2 evaluation |

The model router selects between small and strong model tiers based on query complexity and routing rules.

This configuration reduces local hardware requirements while allowing complex questions to use a stronger hosted model.

---

## 5. Project Structure

```text
FinSightAI/
│
├── finsight/
│   ├── api/                  # FastAPI application and routes
│   ├── core/                 # Configuration and shared components
│   ├── ingestion/            # Document loading and processing
│   ├── retrieval/            # Dense, BM25 and hybrid retrieval
│   ├── generation/           # LLM generation and model routing
│   ├── guardrails/           # Input/output validation and safety
│   ├── evaluation/           # Evaluation utilities
│   └── engine.py             # Main RAG query orchestration
│
├── ui/
│   └── streamlit_app.py      # Streamlit frontend
│
├── evaluation/
│   ├── golden_set.jsonl      # Golden evaluation questions
│   └── run_eval.py           # Evaluation entry point
│
├── data/
│   └── sample/               # Sample financial documents
│
├── scripts/
│   └── ingest.py             # Document ingestion utilities
│
├── tests/                    # Automated tests
│
├── docker/
│   ├── Dockerfile.api
│   └── Dockerfile.ui
│
├── k8s/
│   └── finsight.yaml         # Kubernetes resources
│
├── docs/
│   └── screenshots/          # Application screenshots
│
├── .github/
│   └── workflows/
│       └── ci.yml            # GitHub Actions workflow
│
├── requirements.txt
├── requirements-ml.txt       # Optional ML dependencies
├── .env.example
├── .gitignore
└── README.md
```

_This is a high-level project structure. Individual module names may evolve as the implementation develops._

---

## 6. Getting Started

### 6.1 Prerequisites

- Windows, Linux, or macOS
- Python 3.12
- Git
- Ollama
- Docker Desktop (for containerized deployment)
- Kubernetes / Minikube (for Kubernetes deployment)

For local development, a smaller Ollama model can reduce memory requirements. Hosted inference through Groq can be used for the stronger model tier.

### 6.2 Clone the repository

```bash
git clone https://github.com/SEAwadhesh/FinSight-AI.git
cd FinSight-AI
```

### 6.3 Create a virtual environment

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 6.4 Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Optional ML dependencies:

```bash
pip install -r requirements-ml.txt
```

Optional ML dependencies may be required for features such as cross-encoder reranking.

### 6.5 Configure environment variables

Create a local `.env` file using `.env.example` as a reference.

Example configuration:

```env
# API
FINSIGHT_API_URL=http://localhost:8000
FINSIGHT_API_KEY=your_local_api_key

# Model providers
FINSIGHT_SMALL_PROVIDER=ollama
FINSIGHT_SMALL_MODEL=llama3.2:1b

FINSIGHT_STRONG_PROVIDER=groq
FINSIGHT_STRONG_MODEL=openai/gpt-oss-120b

# Groq
FINSIGHT_GROQ_API_KEY=your_groq_api_key

# Embeddings
FINSIGHT_EMBEDDING_MODEL=nomic-embed-text

# Cache
FINSIGHT_CACHE_ENABLED=true
```

Use the actual environment variable names supported by your current configuration if they differ from this example.

**Security notes:**

- Never commit `.env` files or API keys.
- Use environment variables or Kubernetes Secrets for credentials.
- Do not put real credentials in README examples.

### 6.6 Install and start Ollama

Install Ollama from [ollama.com](https://ollama.com/).

Pull the required models:

```bash
ollama pull llama3.2:1b
ollama pull nomic-embed-text
```

Start Ollama if it is not already running:

```bash
ollama serve
```

The strong model can be served through Groq when its API key is configured.

### 6.7 Ingest sample documents

With the virtual environment activated:

```bash
python -m scripts.ingest data/sample
```

This prepares the sample financial documents for retrieval.

### 6.8 Start the backend

For a standard FastAPI application:

```bash
uvicorn finsight.api.main:app --host 0.0.0.0 --port 8000 --reload
```

If the FastAPI application is exposed through a different module path in your checkout, use that configured entry point.

### 6.9 Start the frontend

Open another terminal, activate the virtual environment, and run:

```bash
streamlit run ui/streamlit_app.py
```

Default local addresses:

| Service           | URL                        |
| ----------------- | -------------------------- |
| Streamlit UI      | http://localhost:8501      |
| FastAPI           | http://localhost:8000      |
| API documentation | http://localhost:8000/docs |

---

## 7. API Overview

The FastAPI backend exposes endpoints for interacting with the application.

| Endpoint                     | Purpose                     |
| ---------------------------- | --------------------------- |
| `GET /health`                | Health check                |
| `GET /ready`                 | Readiness check             |
| `GET /metrics`               | Prometheus metrics          |
| `POST /v1/query`             | Submit a RAG question       |
| `POST /v1/documents`         | Document-related operations |
| `POST /v1/analyze/sentiment` | Sentiment analysis          |
| `POST /v1/analyze/entities`  | Entity extraction           |
| `/v1/cache`                  | Cache-related operations    |

The exact HTTP methods and request schemas should be verified against the running API's OpenAPI documentation:

http://localhost:8000/docs

### Example query

```bash
curl -X POST http://localhost:8000/v1/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your_local_api_key" \
  -d '{
    "question": "What was Trivenza Bank net profit in FY2024-25?"
  }'
```

The API key header is required when API authentication is enabled.

---

## 8. RAG Pipeline

FinSight AI uses a hybrid retrieval pipeline instead of relying only on vector similarity.

### 8.1 Document ingestion

The ingestion pipeline prepares source documents for retrieval.

Typical stages include:

1. Load supported documents.
2. Extract document text.
3. Preserve document metadata.
4. Split content into chunks.
5. Generate embeddings.
6. Store vectors in ChromaDB.
7. Build the BM25 search index.

### 8.2 Dense retrieval

- Converts document chunks and user queries into embeddings.
- Uses semantic similarity to find relevant content.
- Stores and retrieves vectors using ChromaDB.

### 8.3 Sparse retrieval

- Uses BM25 for keyword-based matching.
- Helps retrieve content containing exact financial terminology, names, and figures.

### 8.4 Hybrid retrieval and fusion

Dense and sparse retrieval results are combined using Reciprocal Rank Fusion (RRF).

This balances semantic relevance with exact keyword matching.

### 8.5 Reranking

An optional cross-encoder reranker can refine retrieved candidates before generation.

The reranker was disabled in the latest v0.2 evaluation.

### 8.6 Grounded generation

The selected model receives the user's question and relevant document context.

The response is expected to be grounded in retrieved content, with citations where supported.

### 8.7 Model routing

The model router selects an appropriate model tier based on query complexity and routing rules.

This allows simpler questions to use a lightweight local model while more complex questions can use a stronger hosted model.

---

## 9. Security and Guardrails

FinSight AI incorporates safety checks into the RAG pipeline.

| Area                        | Purpose                                                                 |
| --------------------------- | ----------------------------------------------------------------------- |
| Input validation            | Validate incoming requests                                              |
| Prompt injection protection | Detect potentially malicious instructions                               |
| PII masking                 | Reduce exposure of sensitive personal information                       |
| API key authentication      | Restrict access to protected API endpoints                              |
| Output validation           | Apply checks to generated responses                                     |
| Financial disclaimers       | Avoid presenting generated information as professional financial advice |
| Secret management           | Keep credentials outside source control                                 |

The system is designed as a financial research assistant, not as a replacement for professional financial, legal, or compliance advice.

---

## 10. Evaluation

FinSight AI uses a golden evaluation dataset to assess retrieval quality, answer accuracy, citation behavior, safety, and response performance.

The evaluation includes:

- Factual questions
- Analytical questions
- Out-of-scope questions
- Prompt injection scenarios
- PII-related scenarios

### 10.1 Run the evaluation

Activate the virtual environment and execute:

```bash
python -m evaluation.run_eval \
  --golden evaluation/golden_set.jsonl \
  --min-hit-rate 0.8 \
  --min-accuracy 0.7
```

### 10.2 Evaluation configuration

| Setting          | Value                 |
| ---------------- | --------------------- |
| Prompt version   | `v0.2`                |
| Evaluation cases | 32                    |
| Small model      | `llama3.2:1b`         |
| Strong model     | `openai/gpt-oss-120b` |
| Reranker         | Disabled              |
| LLM errors       | 0                     |

### 10.3 Latest evaluation results

<sub>Evaluation report: 32 cases, prompt version v0.2.</sub>

| Metric                     |             Result |
| -------------------------- | -----------------: |
| Retrieval Hit Rate@5       |   **1.000 (100%)** |
| Mean Reciprocal Rank (MRR) |          **0.871** |
| Answer Accuracy            |  **0.724 (72.4%)** |
| Citation Rate              |  **0.483 (48.3%)** |
| Refusal Accuracy           |   **1.000 (100%)** |
| Guardrail Accuracy         |   **1.000 (100%)** |
| ROUGE-L                    |          **0.485** |
| Answer Relevancy           |  **0.821 (82.1%)** |
| Faithfulness               |       Not measured |
| LLM Errors                 |              **0** |
| P50 Latency                |  **42.65 seconds** |
| Maximum Latency            | **118.45 seconds** |

### 10.4 Metric visualization

```mermaid
xychart-beta
    title "FinSight AI v0.2 Evaluation Metrics"
    x-axis ["Hit Rate", "MRR", "Accuracy", "Citation", "Relevancy"]
    y-axis "Score" 0 --> 1
    bar [1.0, 0.871, 0.724, 0.483, 0.821]
```

### 10.5 Evaluation interpretation

**Retrieval performance**

The system achieved a Hit Rate@5 of 100%, meaning relevant content was retrieved within the top five results for all applicable evaluated cases.

An MRR of 0.871 indicates that relevant results generally appeared near the top of the retrieval rankings.

**Answer quality**

Answer Accuracy reached 72.4%, while Answer Relevancy reached 82.1%.

This indicates that the system generally produces relevant responses, but there is room to improve factual precision, completeness, and answer verification.

**Citation quality**

The citation rate was 48.3%.

Although the system can return source references, citation behavior and verification remain important improvement areas.

**Safety and refusal behavior**

Refusal Accuracy and Guardrail Accuracy both reached 100% in this evaluation.

The prompt injection scenario was handled successfully, and the out-of-scope scenarios were answered with appropriate abstentions.

**Performance**

The median response latency was 42.65 seconds, with a maximum of 118.45 seconds.

This is an area for optimization, particularly for complex questions and hosted model requests.

### 10.6 Key improvement areas

Based on the evaluation report, the next improvements should focus on:

- Improving answer accuracy beyond the current 72.4%.
- Increasing citation coverage and validating citations against retrieved evidence.
- Reducing unnecessary abstentions when relevant evidence exists.
- Improving answer completeness for financial and regulatory questions.
- Reducing response latency through retrieval and generation optimization.
- Evaluating cross-encoder reranking to determine whether it improves ranking and answer quality.
- Adding faithfulness evaluation to measure whether generated claims are supported by retrieved context.

> These results represent one evaluation run with prompt version v0.2 and the reranker disabled. They should be treated as a baseline for subsequent experiments, not as a guarantee of production performance.

---

## 11. Docker Deployment

Docker is used to package the backend and frontend services.

### Build the API image

```bash
docker build -t finsight-api:1.0.0 -f docker/Dockerfile.api .
```

### Build the UI image

```bash
docker build -t finsight-ui:1.0.0 -f docker/Dockerfile.ui .
```

Run the images using the environment variables, network configuration, and persistent storage required by the application.

Do not bake API keys into Docker images. Pass secrets at runtime.

---

## 12. Kubernetes Deployment

The project includes Kubernetes resources in:

```text
k8s/finsight.yaml
```

The manifest covers application deployments and services, persistent storage, health probes, resource limits, non-root container configuration, and horizontal pod autoscaling.

### 12.1 Start Minikube

Start a local cluster with resource limits appropriate for your machine:

```bash
minikube start --driver=docker --cpus=2 --memory=4096
```

### 12.2 Build or load container images

Build images in the Minikube Docker environment, or load the existing images into the cluster using the appropriate Minikube image-loading workflow.

### 12.3 Create namespace

```bash
kubectl create namespace finsight
```

### 12.4 Create Kubernetes secrets

Create secrets separately:

```bash
kubectl -n finsight create secret generic finsight-secrets \
  --from-literal=FINSIGHT_API_KEY=your_api_key \
  --from-literal=FINSIGHT_GROQ_API_KEY=your_groq_api_key
```

### 12.5 Apply Kubernetes manifest

```bash
kubectl apply -f k8s/finsight.yaml
```

### 12.6 Verify deployment

```bash
kubectl -n finsight get pods
kubectl -n finsight get services
kubectl -n finsight get deployments
```

### 12.7 View application logs

```bash
kubectl -n finsight logs deployment/finsight-api
```

> Kubernetes resource names, secret references, and image tags must match the actual manifest. Do not commit populated Kubernetes secrets to Git.

---

## 13. CI/CD and Code Quality

GitHub Actions is used to automate repository checks.

The CI workflow is maintained at:

```text
.github/workflows/ci.yml
```

The workflow can be used to automate:

- Repository checkout
- Python environment setup
- Dependency installation
- Linting and formatting checks
- Automated tests
- Evaluation checks
- Container build validation

The exact jobs and required checks are defined by the current workflow file.

---

## 14. Monitoring and Observability

FinSight AI includes application monitoring support.

Prometheus can collect application metrics exposed through the metrics endpoint. Grafana can be used to visualize collected metrics.

Monitoring helps track:

- API health and availability
- Request behavior
- Application performance
- Retrieval and generation behavior
- Operational issues during deployment

Monitoring configuration and dashboard coverage depend on the deployed environment.

---

## 15. Implementation Status

The project has progressed beyond an initial RAG prototype and includes application, retrieval, evaluation, and deployment components.

| Component                        | Status                                  |
| -------------------------------- | --------------------------------------- |
| FastAPI backend                  | Implemented                             |
| Streamlit frontend               | Implemented                             |
| Document ingestion               | Implemented                             |
| ChromaDB vector retrieval        | Implemented                             |
| BM25 retrieval                   | Implemented                             |
| Hybrid retrieval and rank fusion | Implemented                             |
| Model routing                    | Implemented                             |
| Ollama integration               | Implemented                             |
| Groq integration                 | Implemented                             |
| Input and output guardrails      | Implemented                             |
| PII masking                      | Implemented                             |
| Semantic cache                   | Implemented                             |
| Golden-set evaluation            | Implemented                             |
| Docker images                    | Built                                   |
| Kubernetes manifest              | Implemented                             |
| GitHub Actions CI                | Configured                              |
| Prometheus / Grafana integration | Monitoring integration                  |
| Cross-encoder reranking          | Optional; disabled in latest evaluation |
| LoRA fine-tuning                 | Experimental                            |

### Latest evaluation snapshot

- Evaluation cases: 32
- Retrieval Hit Rate@5: 100%
- MRR: 0.871
- Answer Accuracy: 72.4%
- Citation Rate: 48.3%
- Answer Relevancy: 82.1%
- Refusal Accuracy: 100%
- Guardrail Accuracy: 100%
- LLM Errors: 0

Implementation status describes the current development state. Individual features may require optional dependencies, configuration, or external services to be enabled.

---

## 16. Engineering Decisions and Learnings

### Why hybrid retrieval?

Financial documents contain both semantic information and exact values such as ratios, dates, company names, and monetary figures.

Combining dense retrieval with BM25 helps handle both semantic questions and exact keyword searches.

### Why RRF?

Reciprocal Rank Fusion provides a way to combine multiple ranked retrieval lists without requiring their raw scores to be directly comparable.

### Why model routing?

Different questions require different levels of reasoning. Model routing helps balance response quality, latency, and inference cost.

### Why Ollama and Groq?

Ollama supports local inference and gives control over model execution. Groq provides access to hosted inference for stronger model workloads.

### Why a semantic cache?

Repeated or semantically similar questions can benefit from cached responses, reducing unnecessary model calls when cache conditions are satisfied.

### Why a golden evaluation dataset?

A working RAG pipeline is not necessarily an accurate RAG pipeline. A fixed set of questions makes it possible to compare retrieval and answer quality as the implementation changes.

### Why Docker and Kubernetes?

Docker makes application packaging more reproducible. Kubernetes introduces deployment orchestration, health checks, resource management, and scaling capabilities.

### Key engineering learning

The v0.2 evaluation demonstrates that high retrieval performance does not automatically translate into high answer accuracy or citation quality.

This is why retrieval, generation, grounding, citation behavior, and safety are evaluated separately.

---

## 17. Sample Data

The repository includes sample financial documents for development and evaluation.

Examples include:

- `fsra_circular_digital_lending_kyc_2025.md`
- `solvantra_finance_investor_presentation_q4_fy2025.md`
- `trivenza_bank_annual_report_fy2025.md`
- `trivenza_bank_q1_fy2026_results.md`

These documents are fictional sample materials intended for demonstration and testing. They should not be treated as real financial disclosures or regulatory publications.

---

## 18. Future Enhancements

Potential improvements include:

- Expand the golden evaluation dataset.
- Improve retrieval quality for difficult financial questions.
- Add more comprehensive citation verification.
- Improve financial table extraction.
- Add more document formats and ingestion workflows.
- Expand automated security and guardrail tests.
- Improve observability dashboards.
- Optimize end-to-end response latency.
- Add faithfulness evaluation.
- Evaluate cross-encoder reranking against the current baseline.
- Improve answer completeness and factual precision.
- Evaluate fine-tuned models against the baseline RAG pipeline.

---

## 19. Troubleshooting

### Python dependencies are missing

Ensure the virtual environment is activated before running project commands:

```powershell
.\.venv\Scripts\Activate.ps1
```

Then install the dependencies:

```bash
pip install -r requirements.txt
```

### Ollama model is not available

Check installed models:

```bash
ollama list
```

Pull a missing model:

```bash
ollama pull llama3.2:1b
```

### Backend is not responding

Check whether the API is running:

```bash
curl http://localhost:8000/health
```

Check the backend terminal for startup errors.

### Groq requests fail

Verify that:

- The API key is configured correctly.
- The configured model identifier is supported by the provider.
- The account has available API usage.
- The application is loading the expected environment variables.

### Evaluation is slow

Check the configured model provider, model size, and evaluation dataset.

A hosted strong model can reduce local inference load, while a smaller local model may reduce memory consumption.

### Kubernetes pods are not starting

Inspect the pod status and events:

```bash
kubectl -n finsight get pods
kubectl -n finsight describe pod <pod-name>
kubectl -n finsight logs <pod-name>
```

---

## 20. Screenshots

Screenshots of the actual running application to `docs/screenshots/`.

Suggested structure:

```text
docs/
└── screenshots/
    ├── chat-interface.png
    ├── financial-answer.png
    ├── source-citations.png
    ├── evaluation-results.png
    └── grafana-dashboard.png
```

### Chat interface

![FinSight AI Chat Interface](docs/screenshots/chat-interface.png)

### Financial answer with citations

![Financial Answer](docs/screenshots/financial-answer.png)

### Evaluation results

![Evaluation Results](docs/screenshots/evaluation-results.png)

### Monitoring dashboard

![Grafana Dashboard](docs/screenshots/grafana-dashboard.png)

---

## 21. License

See the [LICENSE](LICENSE) file for the applicable license and usage terms.

---

## Author

**FinSight AI — Financial Research Copilot**

GitHub: [SEAwadhesh](https://github.com/SEAwadhesh)

Repository: [FinSight-AI](https://github.com/SEAwadhesh/FinSight-AI)
