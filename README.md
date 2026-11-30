# langchain-rag-kb

A chatbot over your own knowledge base, **100% open source and self-hosted**: LangGraph + LangChain for the logic, **llama.cpp** to run the model on CPU (no GPU, no paid APIs), **BM25** search over your documents (or, optionally, **Semantica** knowledge graph + local embeddings search) and, optionally, **Langfuse** for observability.

One `docker compose up` starts everything. The model (Qwen3-1.7B, Apache-2.0) is downloaded from HuggingFace on first start.

```
 browser ──▶ chatbot (FastAPI + LangGraph) ──▶ llama (llama.cpp, Qwen3-1.7B)
                │        │
                │        └─▶ knowledge base (BM25, or Semantica graph + embeddings, over ./knowledge, a sitemap or your own source)
                ├─▶ SQLite (conversations, LangGraph checkpointer)
                └─▶ Langfuse (optional: a trace for every request)
```

## Features

- **Simple, lightweight RAG**: for each question, the most relevant excerpts from the knowledge base are sent to the model. Search is BM25 (keywords) by default: no embedding model and no extra RAM.
- **Optional search by meaning** with [Semantica](#semantica-search-optional) (`KB_BACKEND=semantica`): a knowledge graph plus local CPU embeddings, so questions match excerpts even without shared words. BM25 stays as the fallback.
- **Per-conversation memory** with LangGraph's SQLite checkpointer. Recent history is trimmed to fit the context window.
- **Streaming answers** in a simple chat page, with configurable suggested questions. Links and bold text are rendered.
- **Answers in the question's language**: Portuguese or English questions are detected, and the search prefers excerpts in that language.
- **Tuned for CPU**:
  - **Stable prompt order**, so llama.cpp can reuse its cache across requests.
  - **Answer cache** for repeated first questions, which are answered instantly.
  - **Short answers**, and **"thinking out loud" turned off** for Qwen3 models.
- **Doesn't make things up**: it only answers from the knowledge base. When the answer isn't there, it says so and points to a contact.
- **Optional observability**: each conversation is a session in Langfuse, with the search, prompt, answer, tokens, cached tokens and timing.

## Stack and licenses

| Component | Role | License |
|---|---|---|
| [LangGraph](https://github.com/langchain-ai/langgraph) / [LangChain](https://github.com/langchain-ai/langchain) ([docs](https://docs.langchain.com/oss/python/langchain/), [UI docs](https://docs.langchain.com/oss/python/langchain/ui.md)) | Graph, memory, model client | MIT |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-server`) | CPU inference, OpenAI-compatible API | MIT |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (GGUF by [unsloth](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF)) | Model | Apache-2.0 |
| [rank-bm25](https://github.com/dorianbrown/rank_bm25) | Knowledge base search | Apache-2.0 |
| [Semantica](https://github.com/semantica-agi/semantica) + [FastEmbed](https://github.com/qdrant/fastembed) (optional) | Knowledge graph + local embeddings search | MIT / Apache-2.0 |
| [FastAPI](https://github.com/fastapi/fastapi) | API and chat page | MIT |
| [Langfuse](https://github.com/langfuse/langfuse) (optional) | Observability | MIT (core) |

It doesn't use LangGraph Server or LangSmith, which aren't open source. LangGraph runs as a library inside the app.

## Requirements

- Docker with Docker Compose v2.24 or newer.
- **Chatbot only**: 2 vCPUs and ~2 GB of free RAM.
- **With Langfuse**: ~2 GB more RAM.
- **With Semantica** (`KB_BACKEND=semantica`): ~850 MB more RAM, ~600 MB more image and a ~230 MB embedding model.
- ~1.5 GB of disk for the model and images, plus ~3 GB with Langfuse.

## Getting started

```bash
git clone https://github.com/staminna/langchain-rag-kb.git
cd langchain-rag-kb
./scripts/init-env.sh          # creates .env with random secrets
docker compose up -d
```

Open http://localhost:8000. On first start, llama.cpp downloads the model (~1.1 GB). Follow it with `docker compose logs -f llama`.

The default texts (chat page, system prompt and the example knowledge base) are in European Portuguese. Change them in `.env` and `./knowledge`, as described below.

### With Langfuse

```bash
./scripts/init-env.sh --langfuse
docker compose up -d
```

The dashboard is at http://localhost:3000. The admin email and password are in `.env` (`LANGFUSE_ADMIN_EMAIL`, `LANGFUSE_ADMIN_PASSWORD`). Sign-up of new accounts is disabled, and so is telemetry to Langfuse.

Already have a `.env`? To turn Langfuse on, set `COMPOSE_PROFILES=langfuse` and `LANGFUSE_HOST=http://langfuse-web:3000` in it.

## Your knowledge base

Choose the source with `KB_SOURCE` in `.env`. The knowledge base is rebuilt every time the chatbot starts (`docker compose restart chatbot`).

| `KB_SOURCE` | Where the content comes from |
|---|---|
| `folder` (default) | `.md`/`.txt` files in `./knowledge`. Each `#` section is one document. An example is included. |
| `sitemap` | The pages listed in `KB_SITEMAP_URL` (the visible text of each page). |
| `module:function` | Your own Python function, e.g. to read from a CMS or a database. |

A custom source is a `.py` file next to `app.py` that returns a list of documents:

```python
# my_source.py  →  KB_SOURCE=my_source:build_docs
from kb import doc

def build_docs():
    return [
        doc("faq:1", "en", "Opening hours", "https://example.com/contact", ["We're open Monday to Friday, 9am-6pm."]),
    ]
```

Each document has a language (`"pt"`, `"en"` or `"any"`). Versions of the same document in different languages share the first argument (the key). Only one version goes into the prompt, and the one in the question's language is preferred.

To see what the search returns for a question:

```bash
docker compose exec chatbot python kb.py "what are your opening hours?"
```

### Semantica search (optional)

BM25 matches keywords only. With `KB_BACKEND=semantica`, the knowledge base also goes into a [Semantica](https://pypi.org/project/semantica/) knowledge graph (`semantica[langchain]`), and `SemanticaRetriever` searches it by meaning, using local embeddings on CPU:

- **Search by meaning.** Each excerpt is embedded with a small multilingual model (`KB_EMBED_MODEL`, FastEmbed/ONNX, no GPU). A question matches excerpts with a similar meaning, even when they share no words with it.
- **Graph.** Each excerpt is a node, linked to the next excerpt of the same file or page. When an excerpt matches, the ones after it come along too (`KB_GRAPH_HOPS`, default `1`; `0` turns it off), within `KB_MAX_CHARS`.
- **BM25 fallback.** BM25 answers instead when no excerpt reaches `KB_MIN_SCORE` (default `0.3`), when the embedding model doesn't load, or when Semantica fails. Language preference works the same with both.

```bash
echo KB_BACKEND=semantica >> .env
docker compose up -d --build     # rebuild: semantica is only installed when it's turned on
docker compose exec chatbot python kb.py "what are your opening hours?"   # shows which search answered
```

It costs ~600 MB more of image (semantica brings pandas, scipy, scikit-learn, pyarrow and onnxruntime), **~850 MB more of RAM** (mostly the embedding model; it barely grows with the knowledge base), and a ~230 MB model download on first start (kept in `./data/fastembed`). Each start re-embeds the knowledge base: ~13 ms per excerpt on a fast laptop CPU (500 excerpts ≈ 7 s), more on a small server.

#### BM25 vs Semantica

**Search only** (`kb.search`, 300 questions per row, Apple M5 Pro):

| Excerpts | Backend | p50 | p95 | Requests/s (1 thread) | Requests/s (4 threads) | Start | Peak RAM |
|---|---|---|---|---|---|---|---|
| 5 | BM25 | 0.01 ms | 0.02 ms | 63,900 | 45,200 | 0.06 s | 35 MB |
| 5 | Semantica | 2.4 ms | 2.9 ms | 416 | 744 | 1.5 s | 890 MB |
| 500 | BM25 | 0.23 ms | 0.32 ms | 4,350 | 3,960 | 0.3 s | 56 MB |
| 500 | Semantica | 3.0 ms | 3.5 ms | 323 | 652 | 6.9 s | 896 MB |
| 1,330 | BM25 | 0.57 ms | 0.81 ms | 1,720 | 1,280 | 0.75 s | 60 MB |
| 1,330 | Semantica | 3.9 ms | 4.3 ms | 260 | 479 | 17.7 s | 904 MB |

**End to end** (`POST /chat` with the example knowledge base; llama-server with Qwen3-1.7B on CPU only, 4 threads, `--parallel 2`; answer cache off):

| | BM25 | Semantica |
|---|---|---|
| First token, p50 | 0.77 s | 1.51 s |
| Full answer, p50 / mean | 1.41 / 2.33 s | 1.87 / 3.36 s |
| Requests/s, 1 / 2 / 4 clients | 0.43 / 0.58 / 0.64 | 0.30 / 0.58 / 0.73 |
| Prompt tokens per request | 94 | 194 |

- The search itself costs ~3–4 ms, which is nothing next to the model.
- Under load both reach the same requests/s, because the llama-server slots are the limit.
- One question at a time, Semantica answers ~1 s slower. It usually sends 2–4 excerpts where BM25 sends one, so each prompt is ~2× longer. `KB_GRAPH_HOPS=0` or a lower `KB_MAX_CHARS` shortens it.
- On the 5-excerpt example the answers were about the same. Semantica pays off on larger knowledge bases, where questions use different words from the text.

Each end-to-end figure comes from one run of 10–20 requests on a laptop CPU, so take the per-second numbers as rough.

If the content has addresses or text that must not reach the public, set `KB_STRIP_PATTERN` to a regular expression. Anything that matches is removed from the documents.

## Configuration

Everything goes in `.env` (see [.env.example](.env.example)):

| Variable | Default | Purpose |
|---|---|---|
| `BOT_NAME`, `BOT_CONTACT` | `este projeto`, empty | Used in the system prompt and in the "I don't know" answer |
| `SYSTEM_PROMPT` | generated | Replaces the whole system prompt |
| `UI_TITLE`, `UI_INTRO`, `UI_SUGGESTIONS` | | Page title, intro text and suggested questions (separated by `\|`) |
| `LLM_HF_MODEL` | `unsloth/Qwen3-1.7B-GGUF:Q4_K_M` | Any GGUF on HuggingFace (`repo:quantization`) |
| `LLM_CONTEXT`, `LLM_PARALLEL` | `6144`, `2` | Total context and parallel requests: each request gets `LLM_CONTEXT / LLM_PARALLEL` tokens |
| `MAX_ANSWER_TOKENS` | `250` | Maximum answer length |
| `MAX_HISTORY_TOKENS` | `800` | How much history goes into the prompt |
| `KB_MAX_CHARS` | `1600` | How much knowledge base text goes into the prompt (less = faster) |
| `KB_BACKEND` | `bm25` | `semantica` for knowledge graph + embeddings search, with BM25 as fallback (needs `--build`) |
| `KB_EMBED_MODEL`, `KB_GRAPH_HOPS`, `KB_MIN_SCORE` | multilingual MiniLM, `1`, `0.3` | Semantica: embedding model (any FastEmbed model), graph expansion, minimum similarity |
| `LLM_TEMPERATURE` | `0.1` | Low, so answers stick to the excerpts |
| `CHAT_BIND`, `CHAT_PORT` | `127.0.0.1`, `8000` | Where the chatbot listens |

## Speed

Measured on a 4 vCPU server (AMD EPYC, no GPU) with Qwen3-1.7B:

| | |
|---|---|
| Prompt processing | ~127 tokens/s |
| Generation | ~22 tokens/s |
| Typical answer | 2 to 9 s |
| Repeated question (cache) | instant |

What matters most is how much knowledge base text goes into each question (`KB_MAX_CHARS`). A larger model, such as `unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M`, answers better but is ~2.5× slower on CPU.

## Running in production

- The chatbot **has no login**. To publish it, put it behind a reverse proxy (nginx, Caddy, Traefik) with HTTPS and authentication. With nginx, use `proxy_buffering off;` so streaming works.
- The Langfuse dashboard only listens on `127.0.0.1`. Reach it through an SSH tunnel: `ssh -N -L 3000:127.0.0.1:3000 your-server`.
- Conversations are stored in `./data/chat.sqlite`. With Langfuse on, they are stored there too.
- The chatbot container receives the variables from `.env` (`env_file`), including Langfuse passwords it doesn't use. If that bothers you, move the Langfuse secrets to a separate file.

## Developing without Docker

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# optional, for KB_BACKEND=semantica:  .venv/bin/pip install -r requirements-semantica.txt
# a llama-server running on localhost:8080, e.g.:
#   llama-server -hf unsloth/Qwen3-1.7B-GGUF:Q4_K_M --jinja --reasoning-budget 0 -c 6144 --parallel 2
.venv/bin/uvicorn app:app --port 8000
```

## Limitations

- **Small model**: the 1.7B sometimes mixes up information from different excerpts, e.g. attributing a piece of equipment to the wrong room. For more accuracy, use a larger model.
- **Keyword search** (default BM25): it doesn't understand synonyms. If people ask using words that aren't in your documents (e.g. "where are you?" vs "address"), add those words to the section title, or turn on [Semantica search](#semantica-search-optional), which matches by meaning at the cost of more RAM and slightly longer prompts.
- **Language detection** only distinguishes Portuguese and English. Questions in other languages are treated as Portuguese.
- **Limited context** (3072 tokens per request by default): only recent history goes into the prompt.

## License

[MIT](LICENSE)
