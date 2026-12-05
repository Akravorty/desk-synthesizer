import os
import tempfile

import streamlit as st
from sentence_transformers import SentenceTransformer

from index import make_chunks, remove_repeated_lines, search
from ingest import read_file
from synthesize import answer


@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_data(show_spinner=False)
def process_file(name, data):
    suffix = os.path.splitext(name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
        temp.write(data)
    try:
        pages = read_file(temp.name)
    finally:
        os.remove(temp.name)
    pages = [{**page, "source": name} for page in pages]
    return make_chunks(remove_repeated_lines(pages))


st.title("Multimodal Desk Synthesizer")
st.write("Upload PDFs, images or audio, then ask a question.")

files = st.file_uploader(
    "Files",
    type=["pdf", "png", "jpg", "jpeg", "wav", "mp3", "m4a"],
    accept_multiple_files=True,
)
question = st.text_input("Your question")

if st.button("Ask"):
    if not files or not question.strip():
        st.warning("Upload a file and type a question.")
        st.stop()

    chunks = []
    with st.spinner("Reading files..."):
        for file in files:
            found = process_file(file.name, file.getvalue())
            if not found:
                st.warning(f"No text found in {file.name}")
            chunks += found
    if not chunks:
        st.stop()

    with st.spinner("Writing the answer..."):
        results = search(question, chunks, load_embedder(), top_k=5)
        try:
            reply = answer(question, results)
        except ConnectionError:
            st.error("Ollama is not running. Open it and try again.")
            st.stop()

    st.subheader("Answer")
    st.write(reply)
    st.subheader("Sources")
    for number, (_, chunk) in enumerate(results, start=1):
        with st.expander(f"[{number}] {chunk['source']}, page {chunk['page']}"):
            st.write(chunk["text"])
