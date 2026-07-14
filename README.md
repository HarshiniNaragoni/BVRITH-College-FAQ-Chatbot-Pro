# BVRITH College FAQ Chatbot

A production-quality **Retrieval-Augmented Generation (RAG)** chatbot for BVRIT HYDERABAD College of Engineering for Women (BVRITH). The chatbot answers questions from prospective students, parents, and staff using only the official college knowledge base, with every answer citing its source section and a graceful refusal mechanism for out-of-scope queries.

## Project Overview

This system implements a full RAG pipeline — ingesting the BVRITH knowledge base document, indexing it into a vector store, retrieving relevant context for each user question, and generating grounded answers with an LLM. The entire pipeline is evaluated using an 8-dimension test suite with LLM-as-judge scoring and programmatic RAGAS metrics.

## Architecture

```
User Question
    │
    ▼
┌─────────────────────┐
│  ChromaDB Retriever  │  ← Top-k configurable (3-10), optional section filter
│  (text-embedding-3   │
│   -small via OpenRouter)
└────────┬────────────┘
         │ Retrieved chunks (with metadata)
         ▼
┌─────────────────────┐
│  Context Formatter   │  ← Formats chunks + chat history into prompt
│  (prompts.py)        │
└────────┬────────────┘
         │ Formatted prompt
         ▼
┌─────────────────────┐
│  LLM (GPT-4o Mini)   │  ← Generates grounded answer with citations
│  via OpenRouter      │
└────────┬────────────┘
         │ Generated answer
         ▼
┌─────────────────────┐
│  Post-processor      │  ← Citation validation, refusal detection
└────────┬────────────┘
         ▼
   Streamlit Chat UI
   (st.chat_message with inline citations)
```

### Three-LLM Evaluation Pattern

```
LLM #1 (Claude Sonnet)  ──►  Generates 20 test cases (8 dimensions)
LLM #2 (GPT-4o Mini)    ──►  System under test (the chatbot RAG pipeline)
LLM #3 (Claude Sonnet)  ──►  Judge: scores responses per-dimension rubric
```

## Features

- **Grounded Generation**: Answers are produced strictly from the retrieved document context; no hallucination.
- **Citation Enforcement**: Every factual claim cites its source `[Section Name]`.
- **Graceful Refusal**: Out-of-scope questions receive a polite refusal with contact information.
- **Conflict Handling**: When retrieved chunks disagree, both sides are presented with the discrepancy noted.
- **Configurable Retrieval**: Top-k slider (3–10) and section metadata filter in the sidebar.
- **Conversation Memory**: Multi-turn context support via `st.session_state`.
- **8-Dimension Evaluation Suite**: Functional, Quality, Safety, Security, Robustness, Performance, Context, and RAGAS metrics.
- **Visual Dashboard**: Streamlit Evaluation Dashboard tab with per-dimension cards, RAGAS bar charts, and failed-test drill-downs.

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.11+ |
| Orchestration | LangChain |
| Document Loader | Docx2txtLoader (with heading metadata preservation) |
| Text Splitter | RecursiveCharacterTextSplitter (chunk_size=800, chunk_overlap=120) |
| Embeddings | text-embedding-3-small via OpenRouter (1536 dims) |
| Vector Store | ChromaDB (persistent, local) |
| Generation LLM | GPT-4o Mini via OpenRouter |
| Judge / Test-Gen LLM | Claude Sonnet via OpenRouter |
| UI | Streamlit |
| Evaluation | RAGAS (faithfulness, answer_relevancy, context_precision, context_recall) |
| Configuration | python-dotenv (.env) |

## Folder Structure

```
bvrit-faq-chatbot/
├── data/
│   ├── BVRITH_Knowledge_Base.docx   # Source document (grounding data)
│   ├── media/                        # College images (chairman, principal, etc.)
│   └── media_metadata.json           # Metadata for media assets
├── src/
│   ├── __init__.py                   # Source package init
│   ├── ingest.py                     # Document loading → chunking → embedding → Chroma persistence
│   ├── retriever.py                  # Configurable retriever with top-k and section filter
│   ├── prompts.py                    # Grounding system prompt and chat prompt template
│   ├── chatbot.py                    # RAG chain: retrieve → format → generate → parse citations
│   ├── llm_clients.py                # OpenRouter client wrappers (generation, judge, test-gen)
│   └── memory.py                     # Conversation history management for multi-turn context
├── eval/
│   ├── __init__.py                   # Evaluation package init
│   ├── generate_tests.py             # Step A: LLM generates 20 test cases across 8 dimensions
│   ├── run_tests.py                  # Step B: runs test cases against live chatbot
│   ├── judge.py                      # Step C: LLM-as-judge scoring per dimension
│   ├── ragas_eval.py                 # Dimension 08: programmatic RAGAS scoring
│   ├── report.py                     # Step D: compiles evaluation report (JSON + Markdown)
│   └── test_cases.json               # Generated test cases (persisted, versioned)
├── app.py                            # Streamlit entry point (Chat tab + Evaluation Dashboard)
├── requirements.txt                  # Python dependencies
├── .env.example                      # Environment variable template
├── .gitignore                        # Git ignore rules
└── README.md                         # This file
```

## Purpose of Every Directory and File

### `data/`
- **`BVRITH_Knowledge_Base.docx`** — The single source of truth for all chatbot answers. Contains official college information about departments, admissions, fees, placements, facilities, faculty, and contact details.
- **`media/`** — College images (chairman, vice chairman, principal, main building, library) for potential display in the UI.
- **`media_metadata.json`** — JSON metadata describing each media asset (captions, descriptions) for structured display.

### `src/`
- **`__init__.py`** — Package initializer; marks `src/` as a Python package.
- **`ingest.py`** — Loads the `.docx` file, splits it into chunks (heading-aware with `RecursiveCharacterTextSplitter`, chunk_size=800, overlap=120), generates embeddings via OpenRouter, and persists to ChromaDB. Includes change-detection: only re-embeds if the source document hash changed.
- **`retriever.py`** — Wraps ChromaDB as a configurable retriever. Default top-k=5 (range 3–10). Supports optional section metadata filter. Includes standalone CLI test mode (`python -m src.retriever --query "..."`).
- **`prompts.py`** — Defines the grounding system prompt (role, citing rules, refusal instruction, conflict handling) and the `ChatPromptTemplate` used by the RAG chain.
- **`chatbot.py`** — Wires retriever + prompt + LLM into a RAG chain. Handles retrieval, context formatting, generation, citation parsing, and post-processing (missing citation flagging).
- **`llm_clients.py`** — Factory functions for three LLM roles: generation (GPT-4o Mini, temp=0.1), judge (Claude Sonnet, temp=0.0), test-gen (Claude Sonnet, temp=0.7). All use OpenRouter's OpenAI-compatible endpoint.
- **`memory.py`** — Manages conversation history. Converts raw chat history dicts to LangChain message objects for multi-turn context.

### `eval/`
- **`__init__.py`** — Package initializer; marks `eval/` as a Python package.
- **`generate_tests.py`** — Step A: uses Claude Sonnet to generate 20 test cases across 8 dimensions (Functional, Quality, Safety, Security, Robustness, Performance, Context, RAGAS). Outputs `test_cases.json`.
- **`run_tests.py`** — Step B: iterates over test cases, sends each through the live chatbot pipeline, captures `actual_response`, `retrieved_chunks`, and `latency_seconds`. Outputs `results_raw.json`.
- **`judge.py`** — Step C: uses the judge LLM (Claude Sonnet) to score each response against the expected answer per dimension rubrics. Outputs structured verdicts with pass/fail and reasoning.
- **`ragas_eval.py`** — Dimension 08: uses the `ragas` library to compute faithfulness, answer_relevancy, context_precision, and context_recall programmatically.
- **`report.py`** — Step D: compiles all verdicts and RAGAS scores into `evaluation_report.json` and `evaluation_report.md` with pass rate, per-dimension breakdown, weakest dimension, and fix recommendations.

### Root-level files
- **`app.py`** — Streamlit entry point with two tabs: Chat (conversation interface with sidebar controls) and Evaluation Dashboard (report visualization with cards, drill-downs, and RAGAS bar charts).
- **`requirements.txt`** — Pinned Python dependencies for reproducibility.
- **`.env.example`** — Template for environment configuration. Copy to `.env` and fill in your OpenRouter API key and model choices.
- **`.gitignore`** — Excludes `.env`, `__pycache__/`, `chroma_db/`, IDE files, evaluation artifacts, and OS files from version control.
- **`README.md`** — Project documentation.

## Setup Instructions

### Prerequisites
- Python 3.11 or higher
- An [OpenRouter](https://openrouter.ai/) API key

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd bvrit-faq-chatbot
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate   # Linux/Mac
   # or
   venv\Scripts\activate      # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your OpenRouter API key:
   # OPENROUTER_API_KEY=your_key_here
   ```

### Usage

1. **Index the knowledge base**
   ```bash
   python -m src.ingest
   ```
   This loads, chunks, embeds, and persists the document to ChromaDB. Subsequent runs skip re-indexing if the document hasn't changed.

2. **Test retrieval (optional)**
   ```bash
   python -m src.retriever --query "What is the fee structure?"
   ```

3. **Launch the chatbot**
   ```bash
   streamlit run app.py
   ```

4. **Run evaluation suite**
   ```bash
   python -m eval.generate_tests      # Step A: generate 20 test cases
   python -m eval.run_tests           # Step B: run against chatbot
   python -m eval.judge               # Step C: LLM-as-judge scoring
   python -m eval.ragas_eval          # Dimension 08: RAGAS metrics
   python -m eval.report              # Step D: compile report
   ```

## License

This project is developed for academic/college use. All rights reserved.
</write_to_file>