import sys
import pymupdf


def read_pdf(path):
    pages = []
    with pymupdf.open(path) as doc:
        for number, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            if text:
                pages.append({"source": path, "page": number, "text": text})
    return pages


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python src/ingest.py <file.pdf>")

    results = read_pdf(sys.argv[1])
    if not results:
        print("No text found. This may be a scanned PDF.")
    for item in results:
        print(f"--- Page {item['page']} ---")
        print(item["text"][:500])