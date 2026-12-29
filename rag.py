import math
import time

from db import load_chunks
from llm import call_llm, embed_texts

THRESHOLD = 0.5  # measured: unrelated questions max 0.38, correct matches min 0.58


class NoDocumentsError(Exception):
    pass


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return 0 if na == 0 or nb == 0 else dot / (na * nb)


def retrieve(question, k=3):
    chunks = load_chunks()
    if not chunks:
        raise NoDocumentsError("No documents in the database. Run: python ingest.py")
    q = embed_texts([question])[0]
    scored = [(cosine(q, c["embedding"]), c) for c in chunks]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:k]


def build_prompt(question, chunks):
    context = ""
    for i, chunk in enumerate(chunks, start=1):
        context += f"[chunk {i} from {chunk['source']}] {chunk['text']}\n\n"
    return f"""You are an HR assistant. Answer ONLY using the context below.
If the answer is not in the context, say "I don't know."
Answer in one or two sentences. Include the numbers, limits and conditions stated in the context.
Do not add any information, explanation or assumption that is not written in the context.

CONTEXT:
{context}QUESTION:
{question}"""


def _ms(start, end):
    return int((end - start) * 1000)


def ask(question, k=3, threshold=THRESHOLD):
    t0 = time.perf_counter()
    results = retrieve(question, k)
    t1 = time.perf_counter()

    top_score = round(results[0][0], 2)  # best score, even if it was rejected
    good = [(round(score, 2), chunk) for score, chunk in results if score >= threshold]

    if not good:
        return {
            "question": question,
            "answer": "I don't know.",
            "sources": [],
            "prompt": None,
            "top_score": top_score,
            "timing_ms": {"retrieval": _ms(t0, t1), "llm": 0, "total": _ms(t0, t1)},
        }

    chunks = [chunk for score, chunk in good]
    prompt = build_prompt(question, chunks)
    t2 = time.perf_counter()
    answer = call_llm(prompt)
    t3 = time.perf_counter()
    return {
        "question": question,
        "answer": answer,
        "sources": [
            {"score": score, "source": c["source"], "chunk_id": c["chunk_id"], "text": c["text"]}
            for score, c in good
        ],
        "prompt": prompt,
        "top_score": top_score,
        "timing_ms": {"retrieval": _ms(t0, t1), "llm": _ms(t2, t3), "total": _ms(t0, t3)},
    }
