
import streamlit as st
import numpy as np
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import io
import re

st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 RAG Document Assistant")
st.write("Ask questions and get answers directly from your own documents.")

st.info(
    "This application retrieves relevant passages from uploaded "
    "documents and displays them as evidence with source citations."
)

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()


def extract_text(file):
    pages = []

    if file.name.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file.getvalue()))

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            if text.strip():
                pages.append({
                    "text": text,
                    "source": file.name,
                    "page": page_number
                })

    elif file.name.lower().endswith(".txt"):
        text = file.getvalue().decode("utf-8", errors="ignore")

        pages.append({
            "text": text,
            "source": file.name,
            "page": 1
        })

    return pages


def chunk_text(text, chunk_size=120, overlap=30):
    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap

    return chunks


def build_document_database(files):
    database = []

    for file in files:
        pages = extract_text(file)

        for page in pages:
            chunks = chunk_text(page["text"])

            for chunk in chunks:
                database.append({
                    "text": chunk,
                    "source": page["source"],
                    "page": page["page"]
                })

    return database


def create_embeddings(database):
    texts = [item["text"] for item in database]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )

    return embeddings


def retrieve_passages(question, database, embeddings, top_k=3):
    question_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )[0]

    scores = np.dot(embeddings, question_embedding)

    best_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in best_indices:
        results.append({
            "text": database[index]["text"],
            "source": database[index]["source"],
            "page": database[index]["page"],
            "score": float(scores[index])
        })

    return results


uploaded_files = st.file_uploader(
    "Upload your PDF or TXT documents",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

if uploaded_files:
    if st.button("Process Documents"):
        with st.spinner("Reading, chunking and embedding documents..."):
            database = build_document_database(uploaded_files)

            if not database:
                st.error("No readable text found in the uploaded documents.")
            else:
                embeddings = create_embeddings(database)

                st.session_state.database = database
                st.session_state.embeddings = embeddings

                st.success(
                    f"Successfully processed {len(database)} document chunks!"
                )

if "database" in st.session_state:
    st.divider()
    st.subheader("Ask Your Documents")

    question = st.text_input(
        "Enter your question:",
        placeholder="What is this document about?"
    )

    if st.button("Get Answer"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Searching your documents..."):
                results = retrieve_passages(
                    question,
                    st.session_state.database,
                    st.session_state.embeddings
                )

            # Minimum relevance threshold
            relevant_results = [
                result for result in results
                if result["score"] >= 0.25
            ]

            if not relevant_results:
                st.warning("Not found in the documents.")
            else:
                st.subheader("Retrieved Answer")

                st.write(
                    "The following passages are the most relevant "
                    "evidence found in your documents:"
                )

                for number, result in enumerate(
                    relevant_results, start=1
                ):
                    st.markdown(f"### Passage {number}")

                    st.write(result["text"])

                    st.caption(
                        f"Source: {result['source']} | "
                        f"Page: {result['page']} | "
                        f"Similarity: {result['score']:.3f}"
                    )

                    st.divider()

                st.success(
                    "Answer retrieved from your uploaded documents "
                    "with source references."
                )

else:
    st.caption("Upload and process documents to start asking questions.")

st.divider()
st.caption("RAG Document Assistant | UpStartInterns Task 03")
