# ROA RAG App

A small local Retrieval-Augmented Generation (RAG) application for ingesting
CSV, text, and PDF documents, storing their embeddings in Qdrant, and answering
questions with an Ollama-hosted language model.

## Prerequisites

Install the following before setting up the project:

- Python 3.13 or newer
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/)
- [Qdrant](https://qdrant.tech/) (a local installation or Docker)

## Setup

1. Clone the repository and enter the project directory:

   ```bash
   git clone <repository-url>
   cd roa-rag-app
   ```

2. Install the Python dependencies and create the virtual environment:

   ```bash
   uv sync
   ```

3. Start Ollama, then download the chat and embedding models configured in
   `.env`. The application defaults are:

   ```bash
   ollama serve
   ollama pull gemma4:e2b
   ollama pull bge-m3:latest
   ```

   If Ollama is already running as a background service, you do not need to run
   `ollama serve` again.

4. Start Qdrant. For example, with Docker:

   ```bash
   docker run --name roa-rag-qdrant \
     -p 6333:6333 -p 6334:6334 \
     -v roa-rag-qdrant-data:/qdrant/storage \
     qdrant/qdrant
   ```

5. Review `.env` and change any settings that do not match your local services
   or models. The defaults connect to Ollama at `http://localhost:11434`, Qdrant
   at `http://localhost:6333`, and read documents from `./data`.

6. Ingest the documents into Qdrant:

   ```bash
   uv run roa-rag-app ingest
   ```

7. Start an interactive question-and-answer session:

   ```bash
   uv run roa-rag-app chat
   ```

Enter one question at a time. Type `exit` or `quit`, or press Ctrl-D, to leave
the session.

## Configuration

Configuration is loaded from the `.env` file in the project root.

| Variable            | Purpose                                            | Application default           |
|---------------------|----------------------------------------------------|-------------------------------|
| `OLLAMA_BASE_URL`   | Ollama server URL                                  | `http://localhost:11434`      |
| `CHAT_MODEL`        | Model used to generate answers                     | `gemma4:e2b`                  |
| `REASONING_EFFORT`  | Thinking level: `none`, `low`, `medium`, or `high` | `none`                        |
| `EMBEDDING_MODEL`   | Model used to embed documents and questions        | `bge-m3:latest`               |
| `QDRANT_URL`        | Qdrant server URL                                  | `http://localhost:6333`       |
| `QDRANT_API_KEY`    | Optional Qdrant API key                            | Not set                       |
| `QDRANT_COLLECTION` | Collection used to store document vectors          | `roa_warp_inventory_rag_demo` |
| `RETRIEVAL_COUNT`   | Maximum number of chunks retrieved per question    | `4`                           |
| `CHUNK_SIZE`        | Maximum chunk size in characters                   | `700`                         |
| `CHUNK_OVERLAP`     | Character overlap between adjacent chunks          | `100`                         |
| `SCORE_THRESH_HOLD` | Minimum similarity score for retrieved chunks      | `0.1`                         |
| `DATA_DIR`          | Directory containing source documents              | `./data`                      |

If you change the embedding model, use a new Qdrant collection name or remove
and recreate the existing collection before ingesting again. Different embedding
models can produce vectors with incompatible dimensions.

## Folder structure

```text
roa-rag-app/
├── data/                       # Documents loaded during ingestion
│   ├── employees.csv
│   ├── laptop_catalog.txt
│   ├── orders.pdf
│   ├── receipts.pdf
│   └── store_policy.pdf
├── src/
│   ├── core/
│   │   ├── settings.py         # Environment-based application configuration
│   │   └── client_init.py      # Qdrant and embedding client initialization
│   ├── ingestion/
│   │   ├── loader.py           # CSV, text, and PDF document loaders
│   │   ├── chunker.py          # Text splitting and stable chunk IDs
│   │   └── pipeline.py         # End-to-end ingestion into Qdrant
│   ├── retrieval/
│   │   └── retrieval.py        # Similarity search and score filtering
│   ├── generation/
│   │   ├── augment.py          # Formats retrieved chunks as cited context
│   │   └── generator.py        # Prompt and streamed Ollama response generation
│   ├── orchestration/
│   │   ├── ingest.py           # Coordinates the ingestion workflow
│   │   └── chat.py             # Coordinates retrieval, context, and generation
│   └── roa_rag_app/
│       ├── __init__.py         # Package entry point
│       └── cli.py              # Argument parsing and terminal interaction
├── .env                        # Local runtime configuration
├── .python-version             # Project Python version
├── pyproject.toml              # Package metadata, dependencies, and CLI entry
├── uv.lock                     # Reproducible dependency lockfile
└── README.md
```

The ingestion flow loads the fixed filenames declared in
`src/ingestion/loader.py`. To use different filenames or add supported
documents, update its `DATA_FILES` mapping and place the files in `DATA_DIR`.

## How it works

1. `ingest` loads the configured documents and converts them into LangChain
   documents.
2. The documents are split into overlapping chunks and assigned stable IDs.
3. Ollama creates embeddings, which are stored in the configured Qdrant
   collection.
4. `chat` embeds each question and retrieves the most similar chunks from
   Qdrant.
5. The retrieved chunks are formatted as cited context and sent to the chat
   model, which streams the answer to the terminal.

## Common issues

- **Connection refused for Ollama:** ensure Ollama is running and
  `OLLAMA_BASE_URL` is correct.
- **Model not found:** run `ollama pull <model-name>` for both configured models.
- **Connection refused for Qdrant:** start Qdrant and verify `QDRANT_URL`.
- **Collection does not exist:** run `uv run roa-rag-app ingest` before
  starting chat.
- **Required data file is missing:** restore the expected file in `DATA_DIR` or
  update `DATA_FILES` in `src/ingestion/loader.py`.
