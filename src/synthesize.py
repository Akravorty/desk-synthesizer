import sys

import ollama
from sentence_transformers import SentenceTransformer

from index import make_chunks, remove_repeated_lines, search
from ingest import read_file

MODEL = "llama3.2:3b"


def build_prompt(question, results):
    context = "\n\n".join(
        f"[{n}] (page {chunk['page']}) {chunk['text']}"
        for n, (_, chunk) in enumerate(results, start=1)
    )
    return (
        "Answer the question using only the passages below. "
        "Cite passage numbers like [1]. If the answer is not in them, "
        "reply: Not found in the document.\n\n"
        f"Passages:\n{context}\n\nQuestion: {question}"
    )


def answer(question, results):
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": build_prompt(question, results)}],
        options={"temperature": 0},
    )
    return response["message"]["content"]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit('Usage: python src/synthesize.py <file> "your question"')

    path, question = sys.argv[1], sys.argv[2]
    chunks = make_chunks(remove_repeated_lines(read_file(path)))
    if not chunks:
        sys.exit("No text found.")

    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    results = search(question, chunks, embedder, top_k=5)

    print("\nAnswer:\n" + answer(question, results))
    print("\nSources:")
    for n, (_, chunk) in enumerate(results, start=1):
        print(f"[{n}] {chunk['source']}, page {chunk['page']}")
