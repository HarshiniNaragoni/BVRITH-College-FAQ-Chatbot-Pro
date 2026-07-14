# BVRITH College FAQ Chatbot

## Progress

- [x] Phase 1 - Project Setup
- [x] Phase 2 - Environment Setup (dependencies installed, .env configured)
- [x] Phase 3 - Knowledge Base Ingestion (22 chunks indexed to ChromaDB)
- [x] Phase 4 - ChromaDB Indexing (22 vectors stored and verified)
- [x] Phase 5 - Retriever (top-k search with section filter working)
- [x] Phase 6 - Chatbot (full RAG chain: retriever + prompt + LLM)
- [x] Phase 7 - Image Retrieval (media_metadata.json ready in data/)
- [x] Phase 8 - Streamlit UI (modern chat interface with sidebar, image support, citations)
- [x] Phase 9 - Evaluation Suite (heuristic + RAGAS)
  - [x] Phase 9a - Heuristic evaluation (20 questions, 6 metrics, 85% pass rate)
  - [x] Phase 9b - RAGAS LLM-as-judge metrics (faithfulness, answer_relevancy, context_precision, context_recall)
  - [x] evaluation_report.json includes both `metrics` (heuristic) and `ragas_metrics` sections
- [x] Phase 10 - Evaluation Dashboard (tab navigation, KPI cards, metrics bars, category cards, charts, searchable table, failed tests, report details)
- [ ] Final Testing (7 questions tested via CLI — all passing)
