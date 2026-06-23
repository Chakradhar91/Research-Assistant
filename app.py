import streamlit as st
import pdfplumber
import os
from groq import Groq
from sentence_transformers import SentenceTransformer
import chromadb
from dotenv import load_dotenv

load_dotenv()

# Initialize
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
embedder = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.Client()

st.title("📚 AI Research Assistant")
st.subheader("Upload PDFs and ask questions from them!")

# Simple text chunker
def chunk_text(text, size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks

# Upload PDFs
uploaded_files = st.file_uploader(
    "Upload your PDF files",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:
    with st.spinner("Reading and processing PDFs..."):

        # Extract text
        all_text = ""
        for file in uploaded_files:
            with pdfplumber.open(file) as pdf:
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        all_text += text + "\n"

        # Chunk text
        chunks = chunk_text(all_text)

        # Create embeddings
        embeddings = embedder.encode(chunks).tolist()

        # Store in ChromaDB
        collection = chroma_client.get_or_create_collection("docs")
        collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=[f"chunk_{i}" for i in range(len(chunks))]
        )

        st.success(f"✅ {len(uploaded_files)} PDF(s) processed!")
        st.info(f"📄 Total chunks: {len(chunks)}")

        # Question input
        st.markdown("### 💬 Ask a Question")
        question = st.text_input(
            "Type your question:",
            placeholder="e.g. What is the main topic?"
        )

        if st.button("Get Answer") and question:
            with st.spinner("Searching and generating answer..."):

                # Find relevant chunks
                q_embedding = embedder.encode([question]).tolist()
                results = collection.query(
                    query_embeddings=q_embedding,
                    n_results=3
                )
                context = "\n".join(results["documents"][0])

                # Ask Groq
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