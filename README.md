# HR Policy Assistant

A retrieval-augmented generation (RAG) API that answers employee questions about HR policies
using only the company's own documents. It shows its sources, and it says "I don't know"
when the documents do not contain an answer.

> The policy documents in `docs/` are fictional sample data.

## How it works

```
  ingest.py  (run once)                       API (FastAPI)
  ---------------------                       --------------------------------------------------
  docs/*.txt                                  POST /ask  {"question": "..."}
    -> split into chunks                        -> embed the question
       (about 60 words, 1 sentence overlap)     -> compare with stored chunk vectors (cosine)
    -> embed each chunk                         -> keep chunks above the similarity threshold
    -> store text + vector in PostgreSQL        -> none left? answer "I don't know" (no LLM call)
                                                -> otherwise build a grounded prompt, call the LLM
                                                -> return answer + sources + timings
                                                -> log the query in PostgreSQL
```

## Tech stack

- Python, FastAPI, Pydantic
- PostgreSQL, accessed with psycopg 3
- Ollama running locally: `llama3.1` writes answers, `qwen3-embedding:0.6b` creates embeddings
- Planned: swap the local models for AWS Bedrock

## Project layout

| File | Purpose |
|---|---|
| `main.py` | FastAPI app and endpoints |
| `rag.py` | Retrieval, prompt building, and the `ask()` flow |
| `llm.py` | The only file that talks to the model server (easy to swap providers) |
| `chunking.py` | Splits documents into overlapping chunks |
| `ingest.py` | Reads `docs/`, embeds the chunks, stores them in PostgreSQL |
| `db.py` | Schema and all SQL |
| `evaluate.py` | Runs a fixed question set and reports accuracy |
| `docs/` | Sample policy documents |

## Run it locally

Requirements: Python 3.11+, PostgreSQL, and [Ollama](https://ollama.com).

```bash
ollama pull llama3.1
ollama pull qwen3-embedding:0.6b

# create the database (for example in psql): CREATE DATABASE hr_assistant;

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python ingest.py                  # chunk, embed and store the documents
uvicorn main:app --reload         # start the API
```

Open http://127.0.0.1:8000/docs to try the endpoints.

The database connection comes from the `DATABASE_URL` environment variable. By default it
connects to a local database named `hr_assistant` as your current user.

## Endpoints

| Method | Path | What it does |
|---|---|---|
| POST | `/ask` | Answer a question. Returns the answer, sources with scores, and timings |
| GET | `/documents` | Documents and how many chunks each produced |
| GET | `/stats` | Totals, refusal count, and average latency from the query log |
| GET | `/queries?limit=10` | The most recent logged questions |

The API returns `503` with a clear message when the database or the model server is down.

## Evaluation

`evaluate.py` runs 23 fixed questions: 17 that the documents answer (with the expected file and
key facts) and 6 that they cannot answer.

Retrieval results at similarity threshold 0.5:

| Check | Result |
|---|---|
| Top chunk comes from the right document | 17/17 |
| Retrieved context contains the key fact | 17/17 |
| Unanswerable questions refused | 6/6 |

A threshold sweep showed both numbers stay perfect between 0.40 and 0.50, and the threshold was
chosen from measured scores, not guessed.

**Prompt experiment.** In early runs the model sometimes added sentences that were not in the
documents, and once changed a rule's meaning. I added a crude automatic check that flags answer
sentences whose words are mostly missing from the retrieved text. On the 17 answerable questions:

| Prompt | Answers with no unsupported sentence |
|---|---|
| Original | 13/17 |
| Told not to add information | 17/17 |

Limits: one run per prompt on a small question set, and the check measures word overlap, not
truth. I also read the answers by hand. Model output also varies by about one answer between
identical runs.

## Design decisions

- **Refuse early.** If no chunk is similar enough, the API answers "I don't know" without calling
  the model, which avoids invented answers and saves time (about 90 ms instead of several seconds).
- **Ingestion is separate from querying.** Documents are embedded once, not on every start.
- **Sources are returned with every answer** so a reader can check them.
- **Logging never breaks an answer.** A logging failure prints a warning and the answer is still returned.

## Known limitations and next steps

- Chunks sometimes mix two topics because headings have no full stop. Heading-aware chunking is next.
- Similarity is computed in Python after loading all chunks. For larger data, pgvector would move it into the database.
- No authentication and no automated unit tests yet.
- Planned: AWS Bedrock for generation and embeddings, S3 and Lambda for event-driven ingestion, a small web page.
