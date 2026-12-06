
# RAG Document Assistant

## Project Description
RAG Document Assistant is a Python application that answers questions using information from uploaded PDF and TXT documents.

It uses Retrieval-Augmented Generation (RAG) concepts to retrieve relevant document passages and display them with source citations.

## Features
- PDF and TXT document uploading
- Automatic document chunking
- Text embeddings using Sentence Transformers
- Semantic similarity search
- Retrieval of relevant passages
- Source citations with filename and page number
- Honest "Not found in the documents" response
- Simple Streamlit user interface

## Technologies Used
- Python
- Streamlit
- Sentence Transformers
- NumPy
- PyPDF

## Installation

Install the required libraries:

pip install -r requirements.txt

## Run the Application

streamlit run main.py

## How It Works
1. Upload PDF or TXT documents.
2. Extract text from the documents.
3. Split the text into smaller chunks.
4. Generate embeddings for each chunk.
5. Convert the user's question into an embedding.
6. Retrieve the most relevant passages.
7. Display retrieved passages with source citations.
8. If no passage meets the relevance threshold, display "Not found in the documents."

## Expected Outcome
A working document question-answering application that retrieves relevant information from uploaded documents and cites its sources.

## Project
UpStartInterns - Task 03
