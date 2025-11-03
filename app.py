import streamlit as st
import os
import nltk
from PyPDF2 import PdfReader
import google.generativeai as genai
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ----------------------------
# APP SETTINGS
# ----------------------------
st.set_page_config(page_title="Multi-Chunking PDF QA Chatbot", page_icon="🤖")

st.sidebar.title("📂 Navigation")
page = st.sidebar.selectbox(
    "Select Chunking Method",
    (
        "📎 Agentic Chunking",
        "🧾 Sentence-based Chunking",
        "🔁 Overlapping Chunking",
        "📦 Fixed Chunking",
        "🌳 Recursive Chunking",
        "⚡ Direct Gemini PDF Reading"
    )
)

api_key = st.sidebar.text_input("🔑 Enter Gemini API Key:", type="password")
if api_key:
    genai.configure(api_key=api_key)

st.title("📄 Multi-Chunking PDF Q&A Chatbot")


# ----------------------------
# PDFs USED BY YOUR ORIGINAL CODES
# ----------------------------
AGENTIC_PDF = "NFHS-5_Phase-II_0.pdf"
RECURSIVE_PDF = "NFHS-5_Phase-II_0.pdf"


# ----------------------------
# PAGE 1 — AGENTIC CHUNKING
# ----------------------------
if page == "📎 Agentic Chunking":
    st.header("🤖 Agentic Chunking (Samplechatbot2)")

    if not api_key:
        st.warning("Enter your Gemini API Key first")
        st.stop()

    # load PDF (your original code method)
    reader = PdfReader(AGENTIC_PDF)
    text = "".join([p.extract_text() for p in reader.pages])

    def agentic_chunking(text):
        model = genai.GenerativeModel("gemini-2.5-flash-lite")
        prompt = (
            "Split text into meaningful sections separated by '---CHUNK---':\n\n"
            f"{text}"
        )
        chunks = model.generate_content(prompt).text.split("---CHUNK---")
        return [c.strip() for c in chunks if c.strip()]

    chunks = agentic_chunking(text)
    st.success(f"✅ {len(chunks)} AI-generated chunks created")

    question = st.text_input("Ask your question")

    if st.button("Get Answer"):
        relevant = [c for c in chunks if any(w.lower() in c.lower() for w in question.split())]
        if not relevant:
            relevant = chunks[:3]
        context = "\n\n".join(relevant[:5])

        model = genai.GenerativeModel("gemini-2.5-flash-lite")
        ans = model.generate_content(f"Context:\n{context}\n\nQ: {question}").text
        st.write("### ✅ Answer:")
        st.write(ans)


# ----------------------------
# PAGE 2 — SENTENCE-BASED
# ----------------------------
elif page == "🧾 Sentence-based Chunking":
    st.header("🧾 Sentence-based Chunking")

    nltk.download("punkt", quiet=True)
    reader = PdfReader(AGENTIC_PDF)
    text = "".join([p.extract_text() for p in reader.pages])
    sentences = nltk.sent_tokenize(text)

    chunks = [" ".join(sentences[i:i+10]) for i in range(0, len(sentences), 10)]
    st.success(f"✅ Created {len(chunks)} sentence chunks")

    question = st.text_input("Ask your question")

    if question:
        best = max(chunks, key=lambda c: sum(w.lower() in c.lower() for w in question.split()))
        ans = genai.GenerativeModel("gemini-2.5-flash-lite").generate_content(
            f"Context:\n{best}\n\nQ: {question}"
        ).text
        st.write("### ✅ Answer:")
        st.write(ans)


# ----------------------------
# PAGE 3 — OVERLAPPING CHUNKING
# ----------------------------
elif page == "🔁 Overlapping Chunking":
    st.header("🔁 Overlapping Chunking")

    reader = PdfReader(AGENTIC_PDF)
    text = "".join([p.extract_text() for p in reader.pages])

    def overlap(text, size=500, overlap=100):
        chunks = []
        start = 0
        while start < len(text):
            end = start + size
            chunks.append(text[start:end])
            start += size - overlap
        return chunks

    chunks = overlap(text)
    question = st.text_input("Question:")

    if question:
        vec = TfidfVectorizer().fit_transform(chunks + [question])
        idx = cosine_similarity(vec[-1], vec[:-1]).argmax()
        st.write("### ✅ Answer:")
        st.write(chunks[idx])


# ----------------------------
# PAGE 4 — FIXED CHUNKING
# ----------------------------
elif page == "📦 Fixed Chunking":
    st.header("📦 Fixed Chunking")

    reader = PdfReader(AGENTIC_PDF)
    text = "".join([p.extract_text() for p in reader.pages])

    chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]
    st.success(f"✅ {len(chunks)} fixed chunks")

    question = st.text_input("Your question")

    if question:
        best = max(chunks, key=lambda c: sum(w.lower() in c.lower() for w in question.split()))
        st.write("### ✅ Answer:")
        st.write(best[:500] + "...")


# ----------------------------
# PAGE 5 — RECURSIVE CHUNKING
# ----------------------------
elif page == "🌳 Recursive Chunking":
    st.header("🌳 Recursive Character Chunking")

    with pdfplumber.open(RECURSIVE_PDF) as pdf:
        text = "".join([p.extract_text() or "" for p in pdf.pages])

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_text(text)

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeds = model.encode(chunks)

    q = st.text_input("Ask question")

    if q:
        qv = model.encode([q])
        sims = cosine_similarity(qv, embeds)[0]
        top = np.argsort(sims)[-3:][::-1]
        st.write("### ✅ Answer:")
        st.write(" ".join(chunks[i] for i in top))


# ----------------------------
# PAGE 6 — DIRECT GEMINI PDF QA
# ----------------------------
elif page == "⚡ Direct Gemini PDF Reading":
    st.header("⚡ Gemini Direct PDF Q&A (No chunking)")

    model = genai.GenerativeModel("gemini-2.5-flash-lite")

    with open(AGENTIC_PDF, "rb") as f:
        pdf_bytes = f.read()

    pdf_data = {"mime_type": "application/pdf", "data": pdf_bytes}
    q = st.text_input("Ask question")

    if st.button("Ask"):
        out = model.generate_content([q, pdf_data])
        st.write("### ✅ Answer:")
        st.write(out.text)
