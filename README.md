# Research Paper Summarization Engine
### Infosys HackWithInfy L3 Project | RAG + LangChain + OpenAI + FAISS

---

## What This Project Does
An intelligent research assistant that lets users upload any academic PDF and ask natural language questions. Built on a **RAG (Retrieval-Augmented Generation)** pipeline — the same architecture used in enterprise AI systems at companies like Microsoft, Google, and AWS.

---

## Tech Stack
| Component | Technology |
|-----------|-----------|
| LLM | OpenAI GPT-3.5 Turbo |
| RAG Framework | LangChain |
| Vector Database | FAISS (Facebook AI) |
| PDF Parsing | PyPDF |
| Embeddings | OpenAI text-embedding-ada-002 |
| UI | Streamlit |

---

## Setup (4 steps, ~10 minutes)

### 1. Clone / download this project
```bash
cd research_summarizer
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Get OpenAI API key
- Go to https://platform.openai.com/api-keys
- Create a new key (starts with `sk-`)
- You get $5 free credits on signup — enough for 100s of queries

### 4. Run the app
```bash
streamlit run app.py
```
App opens at http://localhost:8501

---

## How It Works (RAG Pipeline)

```
PDF Upload → PyPDFLoader → RecursiveCharacterTextSplitter
                                        ↓
                              800-token chunks
                                        ↓
                         OpenAI text-embedding-ada-002
                                        ↓
                              FAISS Vector Store
                                        ↓
              User Question → Similarity Search → Top 4 chunks
                                        ↓
                         GPT-3.5 + Context → Answer
```

---

## Project Structure
```
research_summarizer/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## Interview Talking Points

### 1-minute pitch
> "I built a Research Paper Summarization Engine using a RAG pipeline. Researchers often spend hours reading papers — my system lets them upload any PDF and ask natural language questions like 'What methodology was used?' or 'What are the key findings?' It chunks the document, embeds it using OpenAI, stores vectors in FAISS, and retrieves the most relevant context to answer questions. The system reduces research reading time from hours to minutes."

### Key architecture decision to mention
**Why RAG instead of just prompting?**
> "LLMs have a context window limit — I can't send a 50-page paper in one prompt. RAG solves this by only retrieving the 3-4 most relevant chunks. It also reduces hallucination because the LLM is grounded in actual document text."

### Scalability answer
> "For enterprise scale with 10,000+ papers, I would replace FAISS with Pinecone or Weaviate for a persistent cloud vector store, add an async ingestion pipeline with Kafka, containerize with Docker and deploy on Kubernetes, and add user auth + a metadata database."

### Innovation angle
> "I would add multi-document comparison, citation graph extraction, and a confidence score showing how well the answer is grounded in the source text."

---

## Sample Test Questions (use these in demo)
- "What is the main research problem this paper addresses?"
- "What dataset was used for experiments?"
- "What is the proposed model architecture?"
- "How does this paper compare to previous work?"
- "What are the limitations mentioned by the authors?"
- "What future work do the authors suggest?"

---

## Download a test paper
Go to https://arxiv.org and search any topic (e.g. "transformer attention"). Download the PDF and upload it to the app.

---

*Built for Infosys HackWithInfy Specialist Programmer L3*
