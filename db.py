import os

import psycopg

# Uses your Mac username by default. Override with the DATABASE_URL environment variable.
DATABASE_URL = os.environ.get("DATABASE_URL", "dbname=hr_assistant host=localhost")

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    filename TEXT NOT NULL UNIQUE,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id SERIAL PRIMARY KEY,
    document_id INT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    text TEXT NOT NULL,
    embedding DOUBLE PRECISION[] NOT NULL,
    UNIQUE (document_id, chunk_index)
);

CREATE TABLE IF NOT EXISTS query_log (
    id SERIAL PRIMARY KEY,
    asked_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    question TEXT NOT NULL,
    answer TEXT,
    answered BOOLEAN NOT NULL,
    top_score DOUBLE PRECISION,
    sources_used INT NOT NULL DEFAULT 0,
    retrieval_ms INT,
    llm_ms INT,
    total_ms INT NOT NULL
);
"""


def get_conn():
    return psycopg.connect(DATABASE_URL)


def init_db():
    with get_conn() as conn:
        conn.execute(SCHEMA)


def load_chunks():
    init_db()  # make sure the tables exist, even before the first ingest
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT d.filename, c.chunk_index, c.text, c.embedding
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            ORDER BY d.filename, c.chunk_index
            """
        ).fetchall()
    return [
        {"source": r[0], "chunk_id": r[1], "text": r[2], "embedding": r[3]}
        for r in rows
    ]


def list_documents():
    init_db()
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT d.filename, COUNT(c.id) AS chunks
            FROM documents d
            LEFT JOIN chunks c ON c.document_id = d.id
            GROUP BY d.filename
            ORDER BY d.filename
            """
        ).fetchall()
    return [{"filename": r[0], "chunks": r[1]} for r in rows]


def log_query(result):
    """Save one question and how it went. `result` is the dictionary returned by ask()."""
    init_db()
    timing = result["timing_ms"]
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO query_log
                (question, answer, answered, top_score, sources_used,
                 retrieval_ms, llm_ms, total_ms)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                result["question"],
                result["answer"],
                bool(result["sources"]),
                result["top_score"],
                len(result["sources"]),
                timing["retrieval"],
                timing["llm"],
                timing["total"],
            ),
        )


def get_stats():
    init_db()
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*)                                        AS total_questions,
                COUNT(*) FILTER (WHERE answered)                AS answered,
                COUNT(*) FILTER (WHERE NOT answered)            AS refused,
                ROUND(AVG(total_ms))                            AS avg_total_ms,
                ROUND(AVG(llm_ms) FILTER (WHERE answered))      AS avg_llm_ms,
                ROUND(AVG(top_score)::numeric, 2)               AS avg_top_score
            FROM query_log
            """
        ).fetchone()
    keys = ["total_questions", "answered", "refused",
            "avg_total_ms", "avg_llm_ms", "avg_top_score"]
    return {k: (float(v) if k.startswith("avg") and v is not None else v)
            for k, v in zip(keys, row)}


def recent_queries(limit=10):
    init_db()
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT asked_at, question, answered, top_score, total_ms
            FROM query_log
            ORDER BY id DESC
            LIMIT %s
            """,
            (limit,),
        ).fetchall()
    return [
        {"asked_at": r[0].isoformat(), "question": r[1], "answered": r[2],
         "top_score": r[3], "total_ms": r[4]}
        for r in rows
    ]
