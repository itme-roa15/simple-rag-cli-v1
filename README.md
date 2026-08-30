# Roa Warp Inventory RAG

A small teaching project that answers questions about the fictional **Roa Warp Inventory** laptop store. It runs locally with:

- [Ollama](https://ollama.com/) for embeddings and answer generation
- [Qdrant](https://qdrant.tech/) for vector search
- [LangChain](https://docs.langchain.com/oss/python/langchain/overview) to connect the RAG steps
- `uv` for Python dependencies and commands

Every employee, customer, email address, order, receipt, product, and policy in `data/` is made up.

## What RAG means

An LLM does not automatically know the contents of our local files. Retrieval-Augmented Generation (RAG) supplies relevant file content before asking the model to answer:

```text
CSV + TXT + PDF files
        |
        v
load documents -> split into chunks -> create embeddings -> save in Qdrant
                                                        |
user question -> question embedding -> similarity search
                                                        |
                                                        v
                              relevant chunks -> prompt -> Ollama answer
```

There are two separate phases:

1. **Ingestion** runs when the source documents change. It loads, chunks, embeds, and stores the data.
2. **Question answering** runs for every question. It retrieves similar chunks and gives only those chunks to the chat model.

The embedding model (`bge-m3`) converts text into vectors: lists of numbers that represent meaning. Qdrant compares the question vector with stored vectors using cosine similarity. The chat model (`gemma4:e2b`) then writes a natural-language answer from the retrieved text.

## Sample data

| File | Format | Contents |
|---|---|---|
| `employees.csv` | CSV | Six store employees and their roles |
| `laptop_catalog.txt` | Text | Five laptops, prices, specs, stock, and warranties |
| `receipts.pdf` | PDF | Three fictional sales receipts |
| `orders.pdf` | PDF | Three matching orders and delivery states |
| `store_policy.pdf` | PDF | Returns, warranty, shipping, pickup, and discount rules |

The PDFs are ready-to-use data files committed directly to the project.

## Prerequisites

- Python 3.14 (the project currently targets `>=3.14`)
- [`uv`](https://docs.astral.sh/uv/)
- Ollama installed on the host
- A Qdrant Docker container exposing port `6333`

Install the Python environment:

```bash
uv sync
```

Confirm or download the two local models:

```bash
ollama list
ollama pull bge-m3
ollama pull gemma4:e2b
```

If Ollama is not already running, start it in another terminal:

```bash
ollama serve
```

Check both HTTP services:

```bash
curl http://localhost:11434/api/tags
curl http://localhost:6333/collections
```

This repository connects to your existing Qdrant container; it does not create or manage that container.

## Run the demo

First, ingest the documents:

```bash
uv run laptop-rag-ingest
```

This setup command replaces only the collection named `roa_warp_inventory_rag_demo`. It does not touch other Qdrant collections.

Start the interactive runtime:

```bash
uv run laptop-rag
```

To display retrieved chunks and similarity scores while chatting:

```bash
uv run laptop-rag --show-context
```

Each chat question is intentionally independent. Conversation memory is left out so students can focus on the basic RAG pipeline.

## Good classroom questions

Try one question for each source type:

```text
Who is the repair technician?                         # employees.csv
Which laptop is suitable for video editing?          # laptop_catalog.txt
How much did Alice Tan pay?                           # receipts.pdf
What is the tracking number for order ORD-1002?       # orders.pdf
Can I return an opened non-defective laptop?          # store_policy.pdf
Who sold ORD-1002 and what is that employee's branch? # cross-document
What is the store's phone number?                     # intentionally unknown
```

Use `--show-context` while teaching. Students can see that retrieval and generation are different operations: a fluent model answer cannot repair missing or poorly retrieved evidence.

## Code walkthrough

The project keeps each RAG concern separate:

```text
Ingestion: ingestion/loaders.py -> ingestion/chunking.py -> ingestion/pipeline.py -> Qdrant
Question:  retrieval/retriever.py -> generation/generator.py -> orchestrator/rag.py -> answer
```

- `core/` contains configuration, service checks, and shared clients.
- `ingestion/` loads files, splits documents, creates embeddings, and indexes Qdrant.
- `retrieval/` searches Qdrant and formats retrieved sources.
- `generation/` builds the grounded prompt and invokes Ollama.
- `orchestrator/` connects retrieval to generation as one RAG operation.
- `ingestion/cli.py` is the separate setup command that prepares Qdrant.
- `cli.py` is the interactive runtime application.

```text
src/simple_rag_v3/
├── core/
│   ├── config.py
│   └── services.py
├── ingestion/
│   ├── loaders.py
│   ├── chunking.py
│   ├── pipeline.py
│   └── cli.py
├── retrieval/
│   └── retriever.py
├── generation/
│   └── generator.py
├── orchestrator/
│   └── rag.py
└── cli.py
```

Important teaching choices:

- **Chunk size:** 700 characters with 100 characters of overlap. Overlap reduces the chance that a useful sentence is separated from its context.
- **Metadata:** Every chunk remembers its filename and PDF page or CSV row. The app uses this to print sources.
- **Top-k:** The four most similar chunks are placed in the prompt. Too few can omit evidence; too many can add noise.
- **Temperature 0:** The chat model is configured for more repeatable answers.
- **Grounding instruction:** The prompt says to use only retrieved context and to admit when the documents do not contain an answer.
- **Deterministic IDs:** The same chunk gets the same Qdrant UUID, which makes the indexing logic easy to discuss.

The application prints retrieved sources itself instead of trusting the model to invent perfect citations.

## Configuration

Defaults work with the requested local setup. To change them, copy `.env.example` to `.env` and edit it:

```bash
cp .env.example .env
```

| Variable | Default |
|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` |
| `QDRANT_URL` | `http://localhost:6333` |
| `QDRANT_API_KEY` | empty; required only when Qdrant authentication is enabled |
| `CHAT_MODEL` | `gemma4:e2b` |
| `EMBEDDING_MODEL` | `bge-m3:latest` |
| `QDRANT_COLLECTION` | `roa_warp_inventory_rag_demo` |
| `RETRIEVAL_COUNT` | `4` |
| `CHUNK_SIZE` | `700` |
| `CHUNK_OVERLAP` | `100` |

After changing the embedding model or source documents, run `uv run laptop-rag-ingest` again. A collection created with one embedding dimension cannot accept vectors with a different dimension.

## Tests

The normal tests do not need Ollama or Qdrant. They verify loaders, metadata, splitting, stable IDs, context formatting, and source labels:

```bash
uv run pytest
```

A live end-to-end check is simply:

```bash
uv run laptop-rag-ingest
uv run laptop-rag --show-context
# Then enter: What is the tracking number for ORD-1002?
```

## Troubleshooting

**Cannot reach Ollama:** run `ollama serve`, then check `curl http://localhost:11434/api/tags`.

**Missing Ollama model:** run the exact `ollama pull ...` command printed by the application.

**Cannot reach Qdrant:** start the existing Docker container and confirm that port `6333` is published. `docker ps` can show active containers.

**Qdrant requires authentication:** copy `.env.example` to `.env`, then set `QDRANT_API_KEY` to the key configured on your container. Never commit the `.env` file.

**Collection does not exist:** run `uv run laptop-rag-ingest` before starting the runtime.

**Answers use old content:** ingestion is not automatic. Run `uv run laptop-rag-ingest` after changing files.

**Weak retrieval:** use `--show-context`, then experiment with the question wording, `RETRIEVAL_COUNT`, and chunk settings. This is a useful classroom demonstration of why RAG quality depends heavily on retrieval.
