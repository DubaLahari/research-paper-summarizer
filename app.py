import streamlit as st
import os
import tempfile

st.set_page_config(page_title="Research Paper Summarizer", page_icon="📄", layout="wide")

st.markdown("""
<style>
    .main-title { font-size: 2rem; font-weight: 700; color: #1a1a2e; }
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

    # Save PDF to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_file.read())
        tmp_path = tmp.name

    # 1. Load PDF
    loader = PyPDFLoader(tmp_path)
    documents = loader.load()

    # 2. Chunk
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(documents)

    # 3. Embed using free HuggingFace embeddings (no API key needed)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 4. Store in FAISS
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # 5. Use Groq LLM (free)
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


# ── UI ──────────────────────────────────────────────────────────────────

st.markdown('<div class="main-title">📄 Research Paper Summarizer</div>', unsafe_allow_html=True)
st.markdown("Upload any research paper PDF and ask questions — powered by **RAG + Groq (Free!)**")

with st.sidebar:
    st.header("⚙️ Configuration")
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
        with st.spinner("Building RAG pipeline... (first time takes 1-2 min to download embedding model)"):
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
    st.caption("Quick questions:")

    presets = ["What is the main research problem?", "What methodology was used?",
               "What are the key results?", "What dataset was used?",
               "What are the limitations?", "What is the future work?"]

    cols = st.columns(2)
    for i, q in enumerate(presets):
        if cols[i % 2].button(q, key=f"p{i}", use_container_width=True):
            st.session_state["preset_q"] = q
            st.rerun()

    default_q = st.session_state.get("preset_q", "")
    question = st.text_input("Your question", value=default_q,
                              placeholder="e.g. What model was proposed?",
                              label_visibility="collapsed")
    if "preset_q" in st.session_state:
        del st.session_state["preset_q"]

    ask_btn = st.button("🔍 Ask", disabled="qa_chain" not in st.session_state, use_container_width=True)

    if ask_btn and question:
        with st.spinner("Searching paper..."):
            try:
                result = st.session_state["qa_chain"].invoke({"query": question})
                if "history" not in st.session_state:
                    st.session_state["history"] = []
                st.session_state["history"].insert(0, {"q": question, "a": result["result"]})
            except Exception as e:
                st.error(f"Error: {str(e)}")

    if st.session_state.get("history"):
        st.subheader("Answers")
        for item in st.session_state["history"]:
            with st.expander(f"Q: {item['q'][:60]}", expanded=(st.session_state["history"].index(item) == 0)):
                st.markdown(f"**Answer:** {item['a']}")
    elif "qa_chain" not in st.session_state:
        st.info("👈 Upload a PDF and process it to start asking questions.")
