# Agentic RAG – Polish Tax Rulings

> A system for searching and analyzing Polish tax rulings using hybrid retrieval, multi-stage query processing, and evidence verification by language models.

**Author:** Michał Jaros

The application allows users to ask natural-language questions about tax matters. It retrieves similar rulings from MongoDB, assesses their actual relevance to the issue at hand, and prepares an answer based on accepted sources. If the evidence is insufficient, the system communicates its limitations rather than generating an unsupported conclusion.

The project uses Python, the OpenAI API, MongoDB Search and Vector Search, Pydantic, and Gradio. Docker enables local execution and deployment to a cloud environment such as Azure.

## Table of contents

- [Features](#features)
- [Architecture and query workflow](#architecture-and-query-workflow)
- [Project structure](#project-structure)
- [Technology stack](#technology-stack)
- [Requirements and MongoDB preparation](#requirements-and-mongodb-preparation)
- [Configuration](#configuration)
- [Running locally](#running-locally)
- [Running with Docker](#running-with-docker)
- [Deployment on Azure](#deployment-on-azure)
- [Usage example](#usage-example)
- [Diagnostics](#diagnostics)
- [Security and limitations](#security-and-limitations)

## Features

- **Query analysis** – identification of the relevant tax act based on the values available in the database.
- **Clarification** – clarification of the applicable act through dialogue with the user when identification is not sufficiently certain.
- **Query decomposition and query rewriting** – breaking complex questions into atomic issues and preparing query variants adapted to the language of the corpus.
- **Hybrid retrieval** – combining vector search over questions with lexical BM25 search over excerpts from rulings' reasoning sections.
- **Reciprocal Rank Fusion (RRF)** – aggregation of subquestion rankings and fusion of results from both retrieval channels.
- **Evidence verification** – parallel assessment of rulings for alignment with the factual circumstances and legal issue.
- **Controlled synthesis** – generating an answer based on accepted evidence or deterministically communicating that sufficient evidence is unavailable.
- **Answer sources** – numbered references to rulings, reference numbers, issuance dates, conditions of applicability, and verbatim excerpts from reasoning sections.
- **Diagnostics** – session state, retrieval statistics, verifier decisions, execution times, and text and JSONL logs.

## Architecture and query workflow

The application is a stateful Agentic RAG system. The `AgenticRAGAgent` orchestrator controls successive stages using a `SessionState` object that stores the query, clarification history, retrieval plan, candidates, evidence assessments, and final answer. The workflow is controlled by Python code; the LLM performs selected tasks rather than independently choosing arbitrary tools.

```mermaid
flowchart TD
    U["User / Gradio"] --> A["Query analysis"]
    A --> C{"Clarification needed?"}
    C -->|Yes| Q["Clarification: user response"]
    Q --> R{"Act identified or round limit reached?"}
    R -->|No| Q
    R -->|Yes| P["Query decomposition and rewriting"]
    C -->|No| P
    P --> D["Dense retrieval: question embeddings"]
    P --> B["BM25 retrieval: reasoning excerpts"]
    D --> DR["Dense ranking aggregation"]
    B --> BR["BM25 ranking aggregation"]
    DR --> F["RRF fusion"]
    BR --> F
    F --> S["Top-N selection"]
    S --> M["Fetch full rulings"]
    M --> V["Parallel evidence verifier"]
    V --> E{"Accepted evidence"}
    E -->|None| N["Insufficient evidence response"]
    E -->|Partial only| T["Deterministic partial findings"]
    E -->|At least one direct| L["LLM synthesis and validation"]
    N --> O["RAGAnswer"]
    T --> O
    L --> O
    O --> UI["Rendering in Gradio"]
```

### 1. Query analysis and planning

The model identifies potential values of the `Ustawa` field. An automatic hard filter is applied only when the reported confidence is high and the value is valid in the database. Otherwise, the agent asks the user for clarification. After the round limit is reached, the pipeline may continue without a hard filter.

The plan contains up to the configured maximum number of subquestions. Each includes a faithful textual variant (`text`), a semantically optimized variant (`retrieval_query`), and approved filters for the applicable act. Example questions from the corpus are used solely as linguistic patterns, not as sources of legal knowledge.

### 2. Hybrid retrieval

| Channel | Resource | Mechanism |
| --- | --- | --- |
| Dense retrieval | `question_vectors` | Query embedding and vector search using `$vectorSearch`. |
| BM25 retrieval | `justification_chunks` | MongoDB Search (`$search`): primary matching against `chunk_text`, supplemented by signals from rewritten queries, keywords, and explicitly referenced legal provisions. |

Results are grouped by source document. RRF aggregates subquestion rankings within each channel and then combines the dense ranking with the BM25 ranking. Fusion is based on rank positions rather than direct comparisons between different similarity scales.

In the current implementation, the stage named `reranking` simply selects the highest-ranked documents from the RRF ranking and preserves their order. It does not run a separate reranking model.

### 3. Evidence verification

The application fetches full rulings for the selected candidates and evaluates their reasoning independently using an LLM with Structured Outputs. The verifier distinguishes between direct (`direct`), partial (`partial`), and weak (`weak`) evidence, and no evidence (`none`).

Acceptance requires alignment with the subject matter and legal issue, document relevance, and an identified answer type other than `not_answered`.

| Evidence strength | Default additional condition |
| --- | --- |
| `direct` | Relevance score of at least 0.65 and direct support for the answer. |
| `partial` | Relevance score of at least 0.75. |
| `weak` / `none` | Document rejected. |

Python validates the permitted legal provisions and checks that the quotation appears verbatim in the text supplied to the verifier. Substantive assessment still depends on the quality of the LLM.

### 4. Answer synthesis

| Mode | Behavior | Additional LLM call |
| --- | --- | --- |
| No accepted documents | Predefined message indicating insufficient evidence. | No |
| `partial_only` | Separate findings from individual documents without combining them into a comprehensive conclusion. | No |
| `exact_direct` | Answer generation from accepted documents and validation of source numbers and the list of legal bases. | Yes |

The output follows the `RAGAnswer` structure: main answer, key findings, legal bases, reported confidence level, caveats, and discrepancies. The renderer displays the result alongside the source material.

## Project structure

```text
Agentic_RAG_app_Azure/
├── app.py                         # Application entry point
├── Dockerfile                     # Container image definition
├── requirements.txt               # Python dependencies
├── .gitignore
├── .dockerignore
└── src/
    └── agentic_rag/
        ├── config.py              # Parameters and environment variables
        ├── stages.py              # Pipeline states
        ├── embedding/
        │   └── openai.py          # Embedding generation
        ├── engine/
        │   ├── agent.py           # Orchestrator and state machine
        │   ├── llm.py             # OpenAI Structured Outputs
        │   ├── mongo.py           # MongoDB access
        │   ├── query_analysis.py
        │   ├── clarification.py
        │   ├── query_decomposition.py
        │   ├── retrieval.py
        │   ├── reranking.py       # Post-RRF selection
        │   ├── verification.py
        │   └── synthesis.py
        ├── prompts/               # LLM instructions
        ├── retrieval/
        │   ├── dense.py
        │   ├── bm25.py
        │   ├── fusion.py
        │   ├── hybrid.py
        │   └── verifier.py
        ├── schemas/
        │   ├── agent_types.py     # DocumentMatch and RAGAnswer
        │   ├── query.py
        │   ├── retrieval.py
        │   └── session.py         # SessionState
        └── ui/
            ├── gradio_app.py      # UI components and callbacks
            └── render.py          # Markdown rendering
```

## Technology stack

| Technology | Project version | Role |
| --- | --- | --- |
| Python | 3.12 (Docker) | Application logic |
| OpenAI SDK | 2.53.0 | LLM, Structured Outputs, and embeddings |
| PyMongo | 4.17.0 | MongoDB communication |
| python-dotenv | 1.2.2 | Environment configuration |
| Gradio | 6.26.0 | Web user interface |
| Pydantic | 2.13.4 | Data contracts and validation |
| MongoDB Search / Vector Search | Depends on the database environment | Text and vector search |
| Docker | — | Containerization |

The default generative model is `gpt-5`, and the default embedding model is `text-embedding-3-large` with 1024 dimensions. Both are configurable. Model availability depends on the OpenAI account and environment.

## Requirements and MongoDB preparation

The application requires:

1. Python 3.12 or Docker.
2. An OpenAI API key with access to the configured generative and embedding models.
3. A running MongoDB database that supports both `$search` and `$vectorSearch`.
4. A prepared corpus of tax rulings, question embeddings, reasoning chunks, and compatible search indexes.

> The application is a query layer over an existing corpus. The repository shown does not include the complete process for acquiring rulings, chunking, indexing, or generating vectors for the entire corpus. Starting an empty MongoDB instance alone is not sufficient for the RAG system to work.

### Collections and indexes

Default database name: `interpretacje`.

| Collection | Data used by the application | Required search index |
| --- | --- | --- |
| `dokumenty` | `_id`, `ID informacji`, `Sygnatura`, `Data wydania`, `Ustawa`, `Uzasadnienie`; additionally `Pytanie`, `Ocena`, `keywords_flat`. | Lookup by `_id`; access to `Ustawa` values. |
| `question_vectors` | `source_document_id`, `source_information_id`, `question_index`, `question_text`, `question_embedding`, `filter_ustawa`, `filter_keywords`. | `question_vector_index_v1`: vector index for `question_embedding` with filtering by `filter_ustawa`. |
| `justification_chunks` | `source_document_id`, `source_information_id`, `chunk_index`, `chunk_text`, `token_count`, `filter_ustawa`, `filter_keywords`, `provisions`. | `justification_bm25_v2`: Search index supporting text, filters for the applicable act and chunk length, as well as keyword and legal provision matching. |

The `source_document_id` identifiers must reference their corresponding `_id` values in the `dokumenty` collection. Vectors stored in the database must be compatible with the model and dimensionality used to embed queries. Changing the model or dimensionality may require regenerating the vectors and rebuilding the index.

The index names, fields, and required operators are determined by the retrieval implementation. Index definitions, analyzers, similarity settings, and corpus data must be prepared in accordance with the environment in which they were created; they are not provisioned when the application starts.

**Connection note:** the MongoDB client explicitly sets `directConnection=True` (assuming an Atlas Local environment). Before deploying to a different database topology, particularly a remote cluster, verify the compatibility of the client configuration and URI.

## Configuration

Create a `.env` file in the root directory of the repository. The values below are an example local configuration — provide your own key and the address of a running database.

```dotenv
OPENAI_API_KEY=
LLM_MODEL=gpt-5

MONGODB_URI=mongodb://127.0.0.1:27017/?directConnection=true
MONGODB_DB=interpretacje
MONGODB_DOCUMENT_COLLECTION=dokumenty
MONGODB_QUESTION_VECTOR_COLLECTION=question_vectors
MONGODB_JUSTIFICATION_CHUNK_COLLECTION=justification_chunks

QUESTION_VECTOR_INDEX=question_vector_index_v1
JUSTIFICATION_BM25_INDEX=justification_bm25_v2

EMBEDDING_PROVIDER=openai
EMBEDDING_MODEL=text-embedding-3-large
EMBEDDING_DIMENSION=1024

PORT=7860
FULL_LOGS_ENABLED=1
```

`config.py` reads the `.env` file without overriding previously set environment variables. The `EMBEDDING_PROVIDER` variable is included in the configuration, but the embedding implementation shown uses OpenAI; setting a different value does not automatically switch providers.

### Retrieval and synthesis parameters

The default values can be changed through environment variables.

| Variable | Default | Description |
| --- | ---: | --- |
| `MAX_CLARIFICATION_ROUNDS` | 3 | Maximum number of rounds for clarifying the applicable act |
| `MAX_SUBQUESTIONS` | 4 | Maximum number of subquestions |
| `DENSE_QUESTION_LIMIT` | 100 | Maximum number of vector matches per subquery |
| `DENSE_DOCUMENT_LIMIT` | 40 | Maximum number of documents in the dense channel |
| `VECTOR_NUM_CANDIDATES` | 800 | Number of Vector Search candidates |
| `BM25_CHUNK_LIMIT` | 100 | Maximum number of matching chunks per subquery |
| `BM25_DOCUMENT_LIMIT` | 40 | Maximum number of documents in the BM25 channel |
| `BM25_MIN_CHUNK_TOKENS` | 50 | Minimum chunk length |
| `SUBQUESTION_RRF_K` | 60 | RRF constant for subquestion aggregation |
| `RRF_K` | 60 | RRF constant for channel fusion |
| `RRF_CANDIDATE_LIMIT` | 20 | Maximum number of candidates after fusion |
| `POST_RRF_LIMIT` | 10 | Maximum number of documents after selection |
| `VERIFIER_CANDIDATE_LIMIT` | 8 | Maximum number of documents to verify |
| `VERIFIER_MAX_WORKERS` | 4 | Maximum number of parallel verifier workers per session |
| `RELEVANCE_SCORE_THRESHOLD` | 0.65 | Acceptance threshold for direct evidence |
| `PARTIAL_RELEVANCE_SCORE_THRESHOLD` | 0.75 | Acceptance threshold for partial evidence |
| `UZASADNIENIE_CHAR_LIMIT` | 60000 | Maximum length of reasoning supplied to the verifier (characters) |
| `EVIDENCE_EXCERPT_MAX_CHARS` | 700 | Maximum length of an accepted quotation (characters) |
| `FULL_LOGS_ENABLED` | 1 | Save session logs to files |
| `LOGS_DIR` | `<PROJECT_ROOT>/logs` | Log directory |

## Running locally

Run the following commands in the root directory of the cloned repository.

### Linux / macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
python app.py
```

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = (Join-Path $PWD "src")
python app.py
```

After configuring `.env` and the database, open **[http://localhost:7860](http://localhost:7860)**.

## Running with Docker

Build the image:

```bash
docker build -t agentic-rag .
```

Run the container:

```bash
docker run --rm --name agentic-rag \
  --env-file .env \
  -p 127.0.0.1:7860:7860 \
  agentic-rag
```

The interface will be available at [http://localhost:7860](http://localhost:7860).

The Dockerfile uses the `python:3.12-slim` image, installs dependencies, sets `PYTHONPATH=/app/src`, and runs the application as a non-root user (`appuser`).

**Important:** the address `127.0.0.1` inside a container refers to the container itself. If MongoDB runs outside it, set `MONGODB_URI` to an address reachable from the container's network (e.g., the MongoDB service name on a shared Docker network). The command above assumes an already running and prepared database.

## Deployment on Azure

The repository includes a Dockerfile, allowing the application image to be used with an Azure service that supports containers. An example deployment workflow:

1. Build the image and publish it to a container registry.
2. Configure the hosting service to run the image on the application port.
3. Supply `OPENAI_API_KEY`, `MONGODB_URI`, and the remaining configuration through environment settings or managed secrets, not through the Dockerfile.
4. Ensure the container can connect to MongoDB and the OpenAI API.
5. Configure authentication, application access, and persistent or external log storage as appropriate for the environment.

`app.py` listens on `0.0.0.0` and selects the port in the following order: `PORT`, `WEBSITES_PORT`, and then `7860`. The Dockerfile sets `PORT=7860` by default, so the hosting service's routing settings must be compatible with it.

Azure serves here as a potential hosting environment. The code uses the standard `OpenAI` client, not `AzureOpenAI`. Detailed configuration for a particular Azure service and a CI/CD pipeline are not part of the described implementation.

## Usage example

1. Open the application interface.
2. Ask a question, for example: “Can interest on financing the purchase of a fixed asset qualify as a tax-deductible expense?” (Polish: „Czy odsetki od finansowania zakupu środka trwałego mogą stanowić koszt uzyskania przychodów?”).
3. If the agent asks you to clarify the applicable act, respond, for example: “This concerns a corporate income tax (CIT) taxpayer” (Polish: „Chodzi o podatnika CIT”).
4. Wait for the rulings to be retrieved and evaluated.
5. Review the answer, referenced documents, conditions, and source quotations. If necessary, expand the **Diagnostyka** (Diagnostics) panel.

This example illustrates how to interact with the application, not an example tax conclusion. The actual answer depends on the corpus data and verification results.

A subsequent question asked after the session has ended starts a new, independent query, even if the message history remains visible in the UI. The **Nowa rozmowa** (New conversation) button clears both the history and the session state.

## Diagnostics

The Gradio diagnostics panel displays the current stage, session state, number of clarification rounds, metadata, and text logs. When `FULL_LOGS_ENABLED=1`, sessions are also saved in the `LOGS_DIR` directory:

- `session_<session_id>.log` – chronological text log.
- `session_<session_id>.jsonl` – structured telemetry, including retrieval results, source documents, verifier results, and the final answer.

Useful metrics include the number of candidates from both channels, their overlap, the RRF ranking, the number of documents found in MongoDB, verification times, the number of accepted pieces of evidence, and the synthesis mode.

If problems occur, check the following first:

- `PYTHONPATH`, if an `agentic_rag` import error occurs;
- `OPENAI_API_KEY` and model availability;
- MongoDB availability, database name, and collection names;
- compatibility of index names, definitions, and embedding dimensionality;
- port availability and the status shown in the diagnostics panel.

## Security and limitations

- Do not store API keys, passwords, or production URIs in the repository or Docker image.
- User questions and supplied excerpts from tax rulings are sent to the OpenAI API. Take this into account when processing confidential data.
- Full logs may contain question and document content as well as model outputs. In production, restrict access to diagnostics, choose an appropriate retention period, and consider `FULL_LOGS_ENABLED=0`. Disabling this flag does not remove text logs stored in session memory. Writing to the container's local filesystem does not guarantee persistence.
- The interface in the implementation shown does not configure its own authentication. Secure access to the application and diagnostics panel before deploying it publicly.
- The system operates on a prepared corpus. It does not guarantee complete results, the currency of all sources, or the consistency of rulings with current law.
- Reasoning sections exceeding the character limit are truncated before the verifier evaluates them, potentially omitting important information. Retrieval limits may also exclude relevant documents.
- Relevance scores and `confidence` are not calibrated probabilities of correctness. Checks of structure, quotations, document numbers, and legal bases reduce some errors but do not substantively verify every sentence of the answer.
- Tax rulings concern specific factual circumstances. The application's answer is informational and does not replace an individual legal analysis or professional tax advice.


