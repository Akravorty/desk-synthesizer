import math
import re
import sys
from collections import Counter

from sentence_transformers import SentenceTransformer

from ingest import read_file

STOPWORDS = {"a", "an", "the", "is", "are", "of", "to", "in", "on", "for", "and",
             "or", "what", "which", "how", "who", "when", "where", "does", "do", "s"}


def line_key(line):
    return re.sub(r"\d+", "", line).strip().lower()


def remove_repeated_lines(pages):
    if len(pages) < 3:
        return pages
    counts = Counter()
    for page in pages:
        counts.update({line_key(line) for line in page["text"].splitlines()})
    repeated = {key for key, n in counts.items() if key and n > len(pages) / 2}
    return [
        {**page, "text": "\n".join(
            line for line in page["text"].splitlines()
            if line_key(line) not in repeated)}
        for page in pages
    ]


def make_chunks(pages, size=80, overlap=30):
    chunks = []
    for page in pages:
        words = page["text"].split()
        for start in range(0, len(words), size - overlap):
            text = " ".join(words[start:start + size])
            chunks.append({"source": page["source"], "page": page["page"], "text": text})
            if start + size >= len(words):
                break
    return chunks


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOPWORDS


def keyword_scores(query, chunks):
    chunk_tokens = [tokens(c["text"]) for c in chunks]
    weights = {
        word: math.log((len(chunks) + 1) / (sum(word in t for t in chunk_tokens) + 1))
        for word in tokens(query)
    }
    total = sum(weights.values()) or 1
    return [sum(w for word, w in weights.items() if word in t) / total
            for t in chunk_tokens]


def search(query, chunks, model, top_k=3):
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    query_vector = model.encode([query], normalize_embeddings=True)[0]
    meaning = vectors @ query_vector
    keywords = keyword_scores(query, chunks)
    scores = [0.6 * float(m) + 0.4 * k for m, k in zip(meaning, keywords)]
    best = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [(scores[i], chunks[i]) for i in best]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit('Usage: python src/index.py <file> "your question"')

    chunks = make_chunks(remove_repeated_lines(read_file(sys.argv[1])))
    if not chunks:
        sys.exit("No text found.")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    for score, chunk in search(sys.argv[2], chunks, model):
        print(f"\n--- Page {chunk['page']} (score {score:.2f}) ---")
        print(chunk["text"])
