from pathlib import Path

from chunking import chunk_text
from db import get_conn, init_db
from llm import embed_texts

DOCS_FOLDER = Path(__file__).parent / "docs"


def ingest_folder(folder=DOCS_FOLDER):
    init_db()
    with get_conn() as conn:  # one transaction: all documents succeed or none do
        for path in sorted(Path(folder).glob("*.txt")):
            text = path.read_text(encoding="utf-8")
            pieces = chunk_text(text)
            vectors = embed_texts(pieces)

            # Re-ingesting a file replaces its old rows (chunks are removed by ON DELETE CASCADE)
            conn.execute("DELETE FROM documents WHERE filename = %s", (path.name,))
            doc_id = conn.execute(
                "INSERT INTO documents (filename) VALUES (%s) RETURNING id",
                (path.name,),
            ).fetchone()[0]

            for i, (piece, vector) in enumerate(zip(pieces, vectors), start=1):
                conn.execute(
                    "INSERT INTO chunks (document_id, chunk_index, text, embedding) "
                    "VALUES (%s, %s, %s, %s)",
                    (doc_id, i, piece, vector),
                )
            print(f"{path.name}: {len(pieces)} chunks stored")


if __name__ == "__main__":
    ingest_folder()
