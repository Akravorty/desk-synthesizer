import os
import sys

import pymupdf
import pytesseract
from faster_whisper import WhisperModel
from PIL import Image

TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


def read_pdf(path):
    pages = []
    with pymupdf.open(path) as doc:
        for number, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            if text:
                pages.append({"source": path, "page": number, "text": text})
    return pages


def read_image(path):
    with Image.open(path) as image:
        text = pytesseract.image_to_string(image).strip()
    return [{"source": path, "page": 1, "text": text}] if text else []


def read_audio(path):
    model = WhisperModel("base", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(path)
    text = " ".join(segment.text.strip() for segment in segments)
    return [{"source": path, "page": 1, "text": text}] if text else []


def read_file(path):
    extension = os.path.splitext(path)[1].lower()
    if extension == ".pdf":
        return read_pdf(path)
    if extension in (".png", ".jpg", ".jpeg"):
        return read_image(path)
    if extension in (".wav", ".mp3", ".m4a"):
        return read_audio(path)
    raise ValueError(f"Unsupported file type: {extension}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python src/ingest.py <file>")

    results = read_file(sys.argv[1])
    if not results:
        print("No text found.")
    for item in results:
        print(f"--- Page {item['page']} ---")
        print(item["text"][:500])
