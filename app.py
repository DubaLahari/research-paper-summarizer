import streamlit as st
import os
import tempfile

st.set_page_config(page_title="Research Paper Summarizer", page_icon="📄", layout="wide")

st.markdown("""
<style>
    .stButton > button { background: #2563eb; color: white; border: none; border-radius: 8px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


def init_rag(pdf_file, groq_key):
    from langchain_community.document_loaders import PyPDFLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    from langchain.chains import RetrievalQA
    from langchain_groq import ChatGroq
    from langchain.prompts import PromptTemplate

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_file.read())
        tmp_path = tmp.name

    loader = PyPDFLoader(tmp_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    llm = ChatGroq(
        groq_api_key=groq_key,
        model_name="llama-3.1-8b-instant",
        temperature=0
    )

    prompt_template = """You are an expert research assistant. Use the context below from a research paper to answer the question clearly.
If the answer is not in the context, say "This information is not found in the paper."

Context:
{context}

Question: {question}

Answer:"""

    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )

    os.unlink(tmp_path)
    return qa_chain, len(chunks), len(documents)


# ── Get Groq key from secrets or sidebar ────────────────────────────────
# Try to get from Streamlit secrets first (for cloud deployment)
try:
    groq_key = st.secrets["GROQ_API_KEY"]
    key_from_secrets = True
except:
    groq_key = None
    key_from_secrets = False

# ── UI ──────────────────────────────────────────────────────────────────

st.markdown("# 📄 Research Paper Summarizer")
st.markdown("Upload any research paper PDF and ask questions — powered by **RAG + Groq LLama3**")

with st.sidebar:
    st.header("⚙️ Configuration")
    if key_from_secrets:
        st.success("✅ API Key loaded from secrets!")
    else:
        groq_key = st.text_input("Groq API Key (FREE)", type="password", placeholder="gsk_...")
        st.caption("Get free key at console.groq.com/keys")
    st.divider()
    st.markdown("**How it works:**")
    st.markdown("1. 📥 Upload PDF\n2. 🔪 Chunk into segments\n3. 🔢 Embed with HuggingFace\n4. 🗃️ Store in FAISS\n5. 🤖 Query with Llama3")
    st.divider()
    st.markdown("**Tech Stack:**")
    st.code("LangChain\nGroq Llama3 (Free)\nFAISS Vector DB\nHuggingFace Embeddings\nStreamlit", language="text")

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("1. Upload Paper")
    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"], label_visibility="collapsed")

    if uploaded_file:
        st.success(f"✅ Uploaded: **{uploaded_file.name}**")

    st.subheader("2. Process")
    process_btn = st.button("🚀 Process Paper", disabled=not (uploaded_file and groq_key), use_container_width=True)

    if process_btn:
        with st.spinner("Building RAG pipeline... (first time takes 1-2 min)"):
            try:
                uploaded_file.seek(0)
                qa_chain, n_chunks, n_pages = init_rag(uploaded_file, groq_key)
                st.session_state["qa_chain"] = qa_chain
                st.session_state["history"] = []
                m1, m2 = st.columns(2)
                m1.metric("Pages", n_pages)
                m2.metric("Chunks", n_chunks)
                st.success("✅ Ready! Ask your questions →")
                with st.spinner("Generating summary..."):
                    result = qa_chain.invoke({"query": "Provide a comprehensive summary: main problem, methodology, key results, and conclusions."})
                    st.session_state["summary"] = result["result"]
            except Exception as e:
                st.error(f"Error: {str(e)}")

    if "summary" in st.session_state:
        st.subheader("Auto Summary")
        st.info(st.session_state["summary"])

with col2:
    st.subheader("3. Ask Questions")

    question = st.text_input("Type your question here:", placeholder="e.g. What are the key results?")

    st.caption("Or click a quick question:")
    presets = [
        "What is the main research problem?",
        "What methodology was used?",
        "What are the key results?",
        "What dataset was used?",
        "What are the limitations?",
        "What is the future work?"
    ]

    cols = st.columns(2)
    for i, q in enumerate(presets):
        if cols[i % 2].button(q, key=f"p{i}", use_container_width=True):
            question = q

    ask_btn = st.button("🔍 Ask", disabled="qa_chain" not in st.session_state, use_container_width=True)

    if (ask_btn or question) and question and "qa_chain" in st.session_state:
        with st.spinner("Searching paper..."):
            try:
                result = st.session_state["qa_chain"].invoke({"query": question})
                st.markdown(f"**Answer:** {result['result']}")
            except Exception as e:
                st.error(f"Error: {str(e)}")

    elif "qa_chain" not in st.session_state:
        st.info("👈 Upload a PDF and process it to start asking questions.")
