import streamlit as st
import pdfplumber
import os
import numpy as np
from groq import Groq
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
embedder = SentenceTransformer("all-MiniLM-L6-v2")

st.title("📚 AI Research Assistant")
st.subheader("Upload PDFs and ask questions from them!")

def chunk_text(text, size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks

def find_similar_chunks(question, chunks, embeddings, top_k=3):
    q_embedding = embedder.encode([question])[0]
    similarities = np.dot(embeddings, q_embedding) / (
        np.linalg.norm(embeddings, axis=1) * np.linalg.norm(q_embedding)
    )
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    return [chunks[i] for i in top_indices]

uploaded_files = st.file_uploader(
    "Upload your PDF files",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:
    with st.spinner("Reading and processing PDFs..."):
        all_text = ""
        for file in uploaded_files:
            with pdfplumber.open(file) as pdf:
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        all_text += text + "\n"

        chunks = chunk_text(all_text)
        embeddings = embedder.encode(chunks)

        st.success(f"✅ {len(uploaded_files)} PDF(s) processed!")
        st.info(f"📄 Total chunks: {len(chunks)}")

        st.markdown("### 💬 Ask a Question")
        question = st.text_input(
            "Type your question:",
            placeholder="e.g. What is the main topic?"
        )

        if st.button("Get Answer") and question:
            with st.spinner("Searching and generating answer..."):
                relevant_chunks = find_similar_chunks(
                    question, chunks, embeddings
                )
                context = "\n".join(relevant_chunks)

                response = client.chat.completions.create(
                    model="llama-3.1-8b-instant",
                    messages=[{
                        "role": "user",
                        "content": f"""Answer based on this context only:

Context: {context}

Question: {question}

Give a clear, detailed answer."""
                    }]
                )

                st.markdown("### 🤖 Answer")
                st.write(response.choices[0].message.content)
