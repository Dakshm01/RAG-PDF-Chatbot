import os
import tempfile

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import (
    ChatHuggingFace,
    HuggingFaceEmbeddings,
    HuggingFacePipeline,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.set_page_config(page_title="Ask Your PDF", page_icon="🦙", layout="centered")

# ---------- Styling and graphics ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=DM+Sans:wght@400;500&display=swap');

    :root {
        --sky: #E6F0F7;
        --ink: #14304A;
        --ridge: #2F5D7C;
        --snow: #FFFFFF;
        --sun: #F2B33D;
    }

    .stApp { background: var(--sky); }
    html, body, [class*="css"], .stMarkdown, p, label { font-family: 'DM Sans', sans-serif; color: var(--ink); }

    header[data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer { visibility: hidden; }

    [data-testid="stSidebar"] { background: #D3E4F0; }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        font-family: 'Bricolage Grotesque', sans-serif;
        color: var(--ink);
    }

    .banner {
        background: linear-gradient(180deg, #BFD9EA 0%, #E6F0F7 100%);
        border-radius: 20px;
        overflow: hidden;
        margin-bottom: 1.25rem;
        position: relative;
    }
    .banner svg { display: block; width: 100%; height: auto; }
    .banner-text { position: absolute; left: 28px; top: 26px; }
    .banner-text h1 {
        font-family: 'Bricolage Grotesque', sans-serif;
        font-weight: 800;
        font-size: 2.1rem;
        line-height: 1.1;
        margin: 0;
        padding: 0;
        color: var(--ink);
    }
    .banner-text p { margin: 6px 0 0; font-size: 1rem; color: var(--ridge); }

    [data-testid="stChatMessage"] {
        background: var(--snow);
        border-radius: 16px;
        padding: 14px 16px;
        box-shadow: 0 1px 0 rgba(20, 48, 74, 0.08);
    }
    [data-testid="stChatMessage"] p { color: var(--ink); }
    </style>

    <div class="banner">
        <svg viewBox="0 0 800 220" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
            <circle cx="690" cy="58" r="26" fill="#F2B33D"/>
            <path d="M0 220 L0 175 L100 150 L190 178 L300 140 L420 110 L520 160 L610 125 L720 160 L800 140 L800 220 Z" fill="#7FA6C2"/>
            <path d="M0 220 L0 195 L90 172 L180 198 L310 160 L430 200 L550 168 L670 202 L800 175 L800 220 Z" fill="#2F5D7C"/>
            <path d="M420 110 L400 134 L420 129 L438 137 Z" fill="#FFFFFF"/>
            <path d="M610 125 L594 144 L610 140 L624 147 Z" fill="#FFFFFF"/>
        </svg>
        <div class="banner-text">
            <h1>Ask Your PDF</h1>
            <p>Upload a document, then ask away.</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------- Models and database (loaded once) ----------
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embeddings():
    return HuggingFaceEmbeddings()


@st.cache_resource(show_spinner="Opening document database...")
def load_vector_store():
    return Chroma(persist_directory="db", embedding_function=load_embeddings())


@st.cache_resource(show_spinner="Loading TinyLlama, this can take a minute the first time...")
def load_model():
    llm = HuggingFacePipeline.from_model_id(
        model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        task="text-generation",
        pipeline_kwargs={
            "max_new_tokens": 400,
            "temperature": 0.5,
            "do_sample": True,
            "return_full_text": False,
        },
    )
    return ChatHuggingFace(llm=llm)


vector = load_vector_store()
model = load_model()

retriever = vector.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3, "fetch_k": 10, "lambda_mult": 0.5},
)

prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an AI assistant created to receive PDF documents and answer "
            "questions about those documents. Answer using only the context below. "
            "If the answer is not in the context, say you could not find it in the "
            "documents.\n\nContext:\n{context}",
        ),
        ("human", "{question}"),
    ]
)

splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)


# ---------- PDF ingestion ----------
def ingest_pdf(uploaded_file):
    """Read a PDF, split it into chunks and store them in the vector database."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name
    try:
        pages = PyPDFLoader(tmp_path).load()
    finally:
        os.remove(tmp_path)

    for page in pages:
        page.metadata["source"] = uploaded_file.name

    chunks = splitter.split_documents(pages)
    if not chunks:
        return len(pages), 0

    # Stable ids mean re-adding the same file replaces its chunks instead of duplicating them
    ids = [f"{uploaded_file.name}-{i}" for i in range(len(chunks))]
    vector.add_documents(chunks, ids=ids)
    return len(pages), len(chunks)


# ---------- Sidebar: upload PDFs ----------
with st.sidebar:
    st.header("Your documents")
    files = st.file_uploader(
        "Upload PDF files", type="pdf", accept_multiple_files=True
    )

    if st.button("Add to knowledge base", disabled=not files, use_container_width=True):
        for f in files:
            with st.spinner(f"Reading {f.name}..."):
                pages, chunks = ingest_pdf(f)
            if chunks:
                st.success(f"{f.name}: {pages} pages, {chunks} chunks added")
            else:
                st.warning(f"{f.name}: no readable text found (scanned PDF?)")

    st.caption(f"Chunks in database: {vector._collection.count()}")

# ---------- Chat ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    avatar = "🦙" if msg["role"] == "assistant" else "🙂"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about your PDFs...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🙂"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🦙"):
        if vector._collection.count() == 0:
            reply = "I don't have any documents yet. Upload a PDF in the sidebar and click **Add to knowledge base** first."
        else:
            with st.spinner("Searching your documents..."):
                docs = retriever.invoke(question)
                context = "\n\n".join(d.page_content for d in docs)
                messages = prompt_template.format_messages(
                    context=context, question=question
                )
                reply = model.invoke(messages).content.replace("</s>", "").strip()
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})