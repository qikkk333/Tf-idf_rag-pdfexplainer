import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import groq
import os
from dotenv import load_dotenv

load_dotenv()

client = groq.Groq(api_key=os.getenv("GROQ_API_KEY"))

PROMPT_TEMPLATE = """You are a precise and intelligent AI assistant.

Your task is to answer the question using ONLY the provided context.

Instructions:
- First, look for a direct answer in the context.
- If a direct answer is not found, look for INDIRECT or RELATED information that can logically answer the question.
- You may infer the answer ONLY if it is strongly supported by the context.
- Do NOT use outside knowledge.
- If no relevant or supporting information exists, say: "Not found in the document".
- Clearly distinguish between:
  - Direct answer
  - Inferred answer (if used)

Response format:
- If direct: give a clear answer.
- If inferred: say "Based on the context, it can be inferred that..." and then answer.

---------------------
Context:
{context}
---------------------

Question:
{question}

Answer:"""


def extract_text(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text


def chunk_text(text, chunk_size=1000, overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += chunk_size - overlap
    return chunks


def get_relevant_chunks(chunks, question, top_k=5):
    if len(chunks) <= top_k:
        return chunks
    vectorizer = TfidfVectorizer()
    all_texts = chunks + [question]
    tfidf = vectorizer.fit_transform(all_texts)
    sims = cosine_similarity(tfidf[-1], tfidf[:-1])[0]
    top_indices = np.argsort(sims)[-top_k:][::-1]
    return [chunks[i] for i in top_indices]


def ask(context, question):
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


# --- UI ---

st.set_page_config(page_title="PDF AI", page_icon="📄")
st.title("📄 PDF AI")
st.caption("Upload a PDF and ask questions about it.")

uploaded = st.file_uploader("Upload PDF", type="pdf")

if uploaded:
    if "chunks" not in st.session_state or st.session_state.get("filename") != uploaded.name:
        with st.spinner("Reading PDF..."):
            text = extract_text(uploaded)
            st.session_state.chunks = chunk_text(text)
            st.session_state.filename = uploaded.name
        st.success(f"Loaded: {uploaded.name} ({len(st.session_state.chunks)} chunks)")

    question = st.text_input("Ask a question about the document")

    if question:
        with st.spinner("Thinking..."):
            relevant = get_relevant_chunks(st.session_state.chunks, question)
            context = "\n\n".join(relevant)
            answer = ask(context, question)
        st.markdown("### Answer")
        st.write(answer)
