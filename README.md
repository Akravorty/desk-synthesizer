# Multimodal Desk Synthesizer

Upload PDFs, images or audio, ask a question, and get an answer with its sources. It uses pretrained models that run on your own computer.

## How it works

1. **Read:** PyMuPDF (PDF), Tesseract (images), faster-whisper (audio)
2. **Search:** text chunks ranked by meaning (all-MiniLM-L6-v2) and keywords
3. **Answer:** Llama 3.2 3B through Ollama, using the retrieved passages
4. **Interface:** Streamlit

## Setup (Windows, Git Bash)

Install Python, [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and [Ollama](https://ollama.com).

~~~bash
git clone https://github.com/Akravorty/desk-synthesizer.git
cd desk-synthesizer
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
ollama pull llama3.2:3b
streamlit run src/app.py
~~~

## Project files

- `src/ingest.py`: reads files
- `src/index.py`: chunking and search
- `src/synthesize.py`: answer generation
- `src/app.py`: web app

## Limitations

- Scanned PDF pages are not read.
- Files are not saved in a database.
- Answers can be wrong, so check the sources.
- Tested only on a few examples; no formal evaluation yet.
