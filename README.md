# 📘 Intelligent Document Question Answering System using RAG and Large Language Models

**Author:** Balraj Jagtap  
**Date:** 9 May 2026

An application that lets you upload a PDF and ask questions about it in plain language. It extracts the text, converts it into embeddings, stores them in a FAISS vector database, retrieves the most relevant passages for your question, and uses a local Large Language Model (Llama 3 via Ollama) to generate an answer based only on that content.

Everything runs **locally**: no API keys, no cloud costs, and your documents never leave your machine.

![RAG Document Q&A home screen](docs/screenshots/home.png)

---

## Table of Contents

1. [Screenshots](#screenshots)
2. [Problem Statement](#problem-statement)
3. [Objective](#objective)
4. [Key Concepts](#key-concepts)
5. [How It Works](#how-it-works)
6. [Tech Stack](#tech-stack)
7. [Installation and Setup](#installation-and-setup)
8. [How to Use](#how-to-use)
9. [Configuration](#configuration)
10. [Project Structure](#project-structure)
11. [Design Decisions](#design-decisions)
12. [Limitations](#limitations)
13. [Future Scope](#future-scope)
14. [License](#license)

---

## Screenshots

### Upload and processing
A sample job description PDF (4,613 characters) is uploaded. The text is extracted, split into 12 chunks and stored in the FAISS vector database.

![Upload and processing](docs/screenshots/upload.png)

### Asking a question
The question is converted into an embedding, matched against the chunks, and the local Llama 3 model generates an answer using only the retrieved context. The retrieved chunks can be expanded for verification.

![Question answering](docs/screenshots/answer.png)

### RAG architecture flow
The Project Flow tab explains the pipeline from PDF upload to final answer.

![RAG architecture flow](docs/screenshots/flow.png)

---

## Problem Statement

Organizations deal with very large documents such as research papers, company reports, legal agreements, medical documents, educational notes and technical documentation. Reading them manually is slow, and users often just need a quick answer.

Traditional search only matches keywords. It cannot understand context, meaning or semantic relationships. Large Language Models, on the other hand, do not know the contents of your private documents.

The solution is **semantic retrieval combined with context-aware generation**, which is exactly what Retrieval Augmented Generation (RAG) provides.

## Objective

To build an AI-powered document question answering system using Retrieval Augmented Generation and Large Language Models.

The project:

- Uploads PDF documents and extracts their text
- Splits the text into overlapping chunks
- Generates embeddings and stores them in a vector database
- Retrieves the most relevant chunks for a question
- Generates an answer grounded in those chunks
- Provides an interactive web interface

---

## Key Concepts

### Generative AI
A branch of AI that generates new content such as text, images, audio, video and code by learning patterns from massive datasets. Examples: ChatGPT, Gemini, Claude, Copilot, Midjourney, DALL·E.  
**In this project:** Llama 3 is the generative engine that writes answers from the retrieved PDF context.

### Large Language Model (LLM)
A deep learning model, based on the Transformer architecture, trained on massive text data. It learns grammar, language structure, reasoning and context by predicting the next token. Examples: GPT, Llama, Gemini, Claude, Mistral.  
**In this project:** Llama 3 understands the question, reads the retrieved context and produces the final answer.

### Embeddings
Numerical vectors that represent the meaning of text. Texts with similar meanings have vectors that are close together.  
**In this project:** the `all-MiniLM-L6-v2` Sentence Transformer converts every chunk and every question into a 384-dimensional vector.

### Vector Database
A store optimized for finding the nearest vectors to a query vector.  
**In this project:** FAISS with `IndexFlatL2` (exact search using L2 distance).

### Semantic Search
Search based on meaning rather than exact keywords. A question like "How do I get my money back?" can match a passage about "refund policy".

### Prompt Engineering
Structuring the input to the LLM. Here the prompt contains the retrieved context, the question, and rules telling the model to answer only from the context.

### RAG (Retrieval Augmented Generation)
Combines two steps:

- **Retrieval:** find the relevant passages in the document.
- **Generation:** the LLM writes an answer using those passages.

RAG reduces common LLM problems: **hallucination**, **lack of private knowledge** and **outdated knowledge**.

### Local AI Deployment
The LLM runs on your own computer through Ollama, which gives privacy, offline use and zero API cost.

---

## How It Works

```mermaid
flowchart TD
    A[PDF Upload] --> B[Text Extraction - PyPDF2]
    B --> C[Chunking - 500 chars, 100 overlap]
    C --> D[Embeddings - Sentence Transformers]
    D --> E[(FAISS Vector Database)]
    F[User Question] --> G[Question Embedding]
    G --> H[Similarity Search - top 3 chunks]
    E --> H
    H --> I[Build Prompt: Context + Question]
    I --> J[Llama 3 via Ollama]
    J --> K[Final Answer in Streamlit]
```

### Step by step

| Step | What happens |
|------|--------------|
| 1 | The user uploads a PDF. |
| 2 | PyPDF2 extracts text from every page. |
| 3 | The text is split into 500-character chunks with 100 characters of overlap, so ideas are not cut off at chunk borders. |
| 4 | Sentence Transformers convert each chunk into an embedding. |
| 5 | The embeddings are stored in a FAISS index. |
| 6 | The user types a question. |
| 7 | The question is converted into an embedding with the same model. |
| 8 | FAISS finds the closest chunk vectors. |
| 9 | The top 3 chunks are retrieved. |
| 10 | The chunks and the question are combined into a prompt. |
| 11 | The prompt is sent to Llama 3 through Ollama's local API. |
| 12 | Llama 3 generates the answer. |
| 13 | The answer is shown in the Streamlit interface, with the retrieved context available to inspect. |

The PDF is processed only once per upload and stored in Streamlit's `session_state`, so follow-up questions are fast.

---

## Tech Stack

| Technology | Purpose |
|------------|---------|
| **Streamlit** | Web-based user interface |
| **PyPDF2** | PDF text extraction |
| **Sentence Transformers** | Embedding generation (`all-MiniLM-L6-v2`) |
| **FAISS** | Vector database and similarity search |
| **NumPy** | Numerical operations on embeddings |
| **Requests** | Communication with the Ollama API |
| **Ollama** | Local LLM runtime |
| **Llama 3** | Large Language Model |
| **RAG** | Retrieval + generation architecture |

---

## Installation and Setup

### Prerequisites

- Python 3.9 or newer
- [Ollama](https://ollama.com/download) installed
- About 8 GB of RAM recommended for Llama 3 (8B)

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt`:

```text
streamlit
PyPDF2
faiss-cpu
numpy
requests
sentence-transformers
```

### 4. Start the local LLM

```bash
ollama pull llama3
ollama run llama3
```

Keep Ollama running in the background.

### 5. Run the app

```bash
streamlit run app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`).

---

## How to Use

1. Open the **Upload PDF** tab and upload a text-based PDF.
2. Wait for the text extraction and vector database creation to finish.
3. Type a question in the **Enter your question** box.
4. Expand **Click here to view retrieved context** to see which parts of the PDF were used.
5. Read the generated answer.

If the answer is not in the document, the model replies: *"I could not find the answer in the uploaded PDF."*

---

## Configuration

| Setting | Where | Default |
|---------|-------|---------|
| Chunk size | `split_text_into_chunks()` | 500 characters |
| Chunk overlap | `split_text_into_chunks()` | 100 characters |
| Chunks retrieved (`top_k`) | `search_relevant_chunks()` | 3 |
| Embedding model | `load_embedding_model()` | `all-MiniLM-L6-v2` |
| LLM model | `ask_llm()` | `llama3` |
| Ollama URL | `ask_llm()` | `http://localhost:11434/api/generate` |
| LLM timeout | `ask_llm()` | 120 seconds |

---

## Project Structure

```text
.
├── app.py              # Main Streamlit application (all logic)
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
├── LICENSE             # MIT License
├── .gitignore          # Files Git should ignore
└── docs/
    └── screenshots/
        ├── home.png    # Home screen
        ├── upload.png  # PDF upload and processing
        ├── answer.png  # Question and generated answer
        └── flow.png    # RAG architecture flow tab
```

### Main functions in `app.py`

| Function | Purpose |
|----------|---------|
| `extract_text_from_pdf` | Reads text from every PDF page |
| `split_text_into_chunks` | Creates overlapping chunks |
| `load_embedding_model` | Loads the embedding model once and caches it |
| `create_vector_database` | Embeds chunks and builds the FAISS index |
| `search_relevant_chunks` | Finds the top-k chunks for a question |
| `ask_llm` | Sends the prompt to Llama 3 and returns the answer |
| `show_project_flow` | Displays the RAG flow in the UI |

---

## Design Decisions

- **Local LLM (Ollama):** privacy and no API cost, at the price of needing a capable machine.
- **`all-MiniLM-L6-v2`:** small, fast and good enough for semantic search on a laptop.
- **FAISS `IndexFlatL2`:** exact search, which is simple and ideal for single-document sizes.
- **Overlapping chunks:** the 100-character overlap keeps context that would otherwise be split between two chunks.
- **Strict prompt:** the model is told to answer only from the context and to give a fixed fallback sentence, which reduces hallucination.
- **Session state caching:** avoids re-embedding the PDF on every question.

---

## Limitations

- Works only with **text-based PDFs**. Scanned PDFs need OCR.
- Chunking is **character-based**, so it can cut words or sentences in half.
- Handles **one PDF at a time**.
- No **chat history**, so follow-up questions do not remember earlier ones.
- Answer quality depends on the local model and on how well the right chunks are retrieved.
- Tables and images inside PDFs are not interpreted.

## Future Scope

- Sentence or paragraph-aware chunking (for example, `RecursiveCharacterTextSplitter`)
- Show page numbers and sources next to each answer
- Support multiple PDFs and other formats (DOCX, TXT)
- Chat history for follow-up questions
- Stream the LLM response token by token
- OCR support for scanned documents
- Sidebar controls for model, chunk size and `top_k`
- Re-ranking retrieved chunks for better accuracy
- Evaluation on a set of test questions to measure accuracy

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## Author

**Balraj Jagtap**  
Built as a hands-on project to learn Generative AI, RAG and local LLM deployment.
