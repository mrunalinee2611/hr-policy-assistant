import re


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [" ".join(p.split()) for p in parts if p.strip()]


def chunk_text(text, max_words=60, overlap_sentences=1):
    """Group sentences into chunks of about max_words words.
    The last sentence(s) of one chunk repeat at the start of the next (overlap)."""
    chunks = []
    current = []
    count = 0
    for sentence in split_sentences(text):
        words = len(sentence.split())
        if current and count + words > max_words:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:]
            count = sum(len(s.split()) for s in current)
        current.append(sentence)
        count += words
    if current:
        chunks.append(" ".join(current))
    return chunks
