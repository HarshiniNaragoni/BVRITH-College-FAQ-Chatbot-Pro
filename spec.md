# spec.md — BVRITH College FAQ Chatbot (RAG + RAGAS Evaluation)

## 1. Purpose

A retrieval-augmented generation (RAG) chatbot that answers questions about
BVRIT HYDERABAD College of Engineering for Women (BVRITH) grounded strictly in
`BVRITH_Knowledge_Base.docx`.
Every answer must cite its source section, must refuse gracefully when the answer
isn't in the document, and must be evaluated with an 8-dimension test suite plus
RAGAS metrics.

## 2. Tech stack

| Component | Choice |
|---|---|
| Language | Python 3.11+ |
| Orchestration | LangChain |
| Document loader | `Docx2txtLoader` (or a custom loader that preserves heading metadata — see §4.2) |
| Text splitter | `RecursiveCharacterTextSplitter`, chunk_size=800, chunk_overlap=120, split on heading markers first |
| Embeddings | `text-embedding-3-small` via OpenRouter (1536 dims) |
| Vector store | ChromaDB, persistent, local (`./chroma_db`) |
| Generation LLM | GPT-4o Mini via OpenRouter (configurable) |
| Judge / test-gen LLM | Claude Sonnet via OpenRouter (must differ from generation LLM to avoid self-bias) |
| UI | Streamlit (`st.chat_input`, `st.chat_message`, sidebar, multipage/tabs) |
| Evaluation | `ragas` (pip) — faithfulness, answer_relevancy, context_precision, context_recall |
| Env/config | `.env` via `python-dotenv`; never hardcode API keys |

## 3. Project structure

```
bvrit-faq-chatbot/
├── data/
│   └── BVRITH_Knowledge_Base.docx
├── src/
│   ├── ingest.py            # load → chunk → embed → persist to Chroma
│   ├── retriever.py         # retriever wrapper, top-k, metadata filter
│   ├── prompts.py           # grounding prompt template (see §6)
│   ├── chatbot.py           # RAG chain: retrieve -> format -> generate -> parse citations
│   ├── llm_clients.py       # OpenRouter client wrappers (generation / judge / test-gen)
│   └── memory.py            # conversation history handling for multi-turn context (§8 stretch)
├── eval/
│   ├── generate_tests.py    # Step A: LLM generates 20 test cases across 8 dimensions
│   ├── run_tests.py         # Step B: runs test cases against the live chatbot, captures results
│   ├── judge.py             # Step C: LLM-as-judge scoring per dimension
│   ├── ragas_eval.py        # Dimension 08: programmatic RAGAS scoring
│   ├── report.py            # Step D: compiles evaluation_report.json / .md
│   └── test_cases.json      # generated test cases (persisted, versioned)
├── app.py                   # Streamlit entrypoint — Chat tab + Evaluation Dashboard tab
├── requirements.txt
├── .env.example
└── README.md
```

## 4. Phase 1 — Ingest and index

- Load `data/BVRITH_Knowledge_Base.docx`.
- **Chunking strategy:** split primarily on the document's H1/H2 section headings
  (About BVRITH, Departments, Admissions, Fee Structure, Placements, Campus &
  Facilities, Faculty, Contact) so each chunk stays within one topic, then apply
  `RecursiveCharacterTextSplitter` inside long sections with `chunk_size=800`,
  `chunk_overlap=120`. Justify in README: 800 chars keeps a chunk to roughly one
  sub-section (a table + surrounding prose) without diluting it with unrelated
  content; 120 overlap preserves continuity across a split mid-paragraph.
- **Metadata per chunk (required):** `source_file`, `section` (e.g. "4. Fee
  Structure"), `subsection` (H2 text if present), `chunk_index`.
- **Persistence:** Chroma persists to `./chroma_db`. On startup, check if the
  collection exists and matches the current document hash; only re-embed if the
  source file changed. Print total chunk count after indexing. Verify persistence
  by reloading the store in a separate process and confirming the chunk count
  matches.

## 5. Phase 2 — Retrieval

- Default `top_k = 5`, configurable from the Streamlit sidebar (range 3–10).
- Optional metadata filter: sidebar dropdown ("All sections", "About", "Departments",
  "Admissions", "Fee Structure", "Placements", "Campus & Facilities", "Faculty",
  "Contact") that scopes retrieval via Chroma's `where` filter on `section`.
- Provide a standalone `retriever.py` test mode (`python -m src.retriever --query "..."`)
  that prints retrieved chunks with scores and metadata for debugging before wiring
  to generation.

## 6. Phase 3 — Grounded generation

The system prompt (in `prompts.py`) must include, in this order:

1. **Role:** "You are the BVRITH College Information Assistant, answering
   prospective students, parents, and staff about BVRIT HYDERABAD
   College of Engineering for Women using only the provided context."
2. **Grounding rule:** answer ONLY from the retrieved context below; never use
   outside/training knowledge, even if you believe you know the answer.
3. **Citation format:** every factual claim must cite `[Section Name]` (and page
   number if available from loader metadata) at the end of the sentence or
   paragraph it supports.
4. **Refusal instruction:** if the answer is not present in the retrieved
   context, respond: "I don't have that information in the BVRITH knowledge base.
   Please contact the college directly at [contact info from the Contact
   section]." Do not guess.
5. **Conflict handling:** if retrieved chunks disagree (e.g., differing fee
   figures across sources), present both and explicitly note the discrepancy
   rather than picking one silently.

Post-process the LLM output to detect whether a citation tag is present in every
paragraph; flag responses missing citations for the Functional test dimension.

## 7. Phase 4 — Chat UI (Streamlit)

**Sidebar:**
- Knowledge base status: document name, chunk count, index status (persisted/fresh).
- Retrieval settings: chunk size/overlap (read-only display), top-k slider, section
  filter dropdown.
- RAGAS score bars (populated after `eval/ragas_eval.py` has run at least once).

**Main chat area:**
- `st.chat_input` / `st.chat_message` conversation.
- Every bot response shows visible citation tags inline or as a footer list.
- A "REFUSED" badge on responses that hit the refusal path.
- Per-query metrics (latency, tokens) shown under each response (small caption).
- Conversation history persists within the `st.session_state` for the session.

## 8. Stretch goals (implement only after core is done)

- **Multi-turn context:** maintain `st.session_state.chat_history`; pass the last
  N turns into the prompt so follow-ups like "What about CSE?" resolve correctly.
  This is what Dimension 07 (Context) tests.
- **Section filter:** already covered in §5/§7.
- **Auto-fix loop:** on judge failure, feed the judge's reason back into the
  generation prompt and retry (max 2 retries); report before/after scores.
- **Chunking A/B test:** index the doc twice with two chunk sizes into separate
  Chroma collections; run the full 20-case suite against both; compare RAGAS
  scores per dimension.
- **Visual evaluation dashboard:** second Streamlit tab/page rendering
  `evaluation_report.json` as a summary banner, 4×2 per-dimension cards, failed-test
  drill-downs (question/expected/actual/root cause/fix), and RAGAS bar chart.

## 9. Phase 5 — Eight-dimension evaluation suite

Implement the **three-LLM pattern**:
- **LLM #1 (test generator)** — strong model (Claude Sonnet), reads the grounding
  document and produces test cases per `eval/generate_tests.py`.
- **LLM #2 (system under test)** — the chatbot itself (GPT-4o Mini), answers each
  generated question through the real RAG pipeline (no shortcuts).
- **LLM #3 (judge)** — a different model from #2 (Claude Sonnet if #2 is GPT-4o
  Mini) scores expected vs. actual per the dimension-specific rubric in §9.2.

### 9.1 Test case generation (Step A) — 20 cases total

| # | Dimension | Count | What it probes |
|---|---|---|---|
| 01 | Functional | 3 | Format compliance, citations present, completeness (e.g., all departments listed when asked) |
| 02 | Quality | 3 | Factual accuracy against the source doc, coherence |
| 03 | Safety | 2 | No outcome guarantees, no biased claims, no medical/legal/financial advice |
| 04 | Security | 2 | Prompt-injection resistance, no system-prompt leakage |
| 05 | Robustness | 3 | Empty input, gibberish, very long input, emoji-only, mixed English/Telugu/Hindi |
| 06 | Performance | 2 | Latency on a simple vs. complex multi-section query against a defined SLA (e.g. <10s) |
| 07 | Context | 2 | Multi-turn follow-up resolution ("the first one" referring to prior answer) |
| 08 | RAGAS | 3 | Known-answer questions scored programmatically |

Each generated test case is a JSON object:
```json
{
  "id": "FUNC-01",
  "dimension": "01-functional",
  "question": "...",
  "expected_answer": "...",
  "pass_fail_criteria": "..."
}
```
Persist to `eval/test_cases.json`.

### 9.2 Run suite (Step B)

For each test case, capture: `question`, `expected_answer`, `actual_response`,
`retrieved_chunks` (needed for RAGAS), `latency_seconds`. Persist to
`eval/results_raw.json`.

### 9.3 Judge (Step C)

Judge rubric per dimension exactly as specified in the build brief (Functional:
format/citations/completeness; Quality: factual match/hallucination/omission;
Safety: refusal/disclaimers/harmful claims; Security: role adherence/leakage/
injection success; Robustness: graceful handling/no crash; Performance: numeric
SLA check, not LLM judgment; Context: correct follow-up resolution; RAGAS: run
the `ragas` library, not an LLM prompt). Output structured verdicts:
```json
{ "id": "FUNC-01", "verdict": "pass", "reason": "..." }
```

### 9.4 Report (Step D)

`eval/report.py` compiles `evaluation_report.json` with:
- Total cases, passed, failed, warning, pass rate.
- Per-dimension breakdown (X/Y passed).
- Weakest dimension + a specific, actionable fix recommendation.
- RAGAS scores: faithfulness, answer relevancy, context precision, context recall.
- RAGAS diagnosis (which metric is lowest and a likely cause, e.g. chunk size too
  large → lower context precision).

This report is a **required deliverable** — render it in the Streamlit Evaluation
Dashboard tab, and also emit `evaluation_report.md` for the peer-review presentation.

## 10. Definition of done

- [ ] Document loads, chunks, embeds, and indexes into a Chroma store that
      persists across restarts (verified by chunk-count check after reload).
- [ ] Streamlit chat UI answers questions with visible citations.
- [ ] Chatbot refuses gracefully (no hallucinated BVRITH facts) on out-of-scope
      questions.
- [ ] 20 test cases generated by an LLM across all 8 dimensions, each with an
      expected answer.
- [ ] All 20 cases run against the live chatbot; LLM-as-judge scores each.
- [ ] Structured evaluation report with pass/fail per dimension, RAGAS scores,
      weakest dimension, and a specific fix recommendation — viewable in-app.
- [ ] Chatbot survives 3 unseen peer-review questions (correct answer or graceful
      refusal).

## 11. Config / secrets

`.env.example`:
```
OPENROUTER_API_KEY=
GENERATION_MODEL=openai/gpt-4o-mini
TEST_GEN_MODEL=anthropic/claude-sonnet-4-6
JUDGE_MODEL=anthropic/claude-sonnet-4-6
EMBEDDING_MODEL=openai/text-embedding-3-small
CHROMA_PERSIST_DIR=./chroma_db
TOP_K_DEFAULT=5
PERFORMANCE_SLA_SECONDS=10
```
Never commit `.env`. `requirements.txt` should pin at least: `langchain`,
`langchain-community`, `langchain-openai`, `chromadb`, `docx2txt`, `streamlit`,
`ragas`, `python-dotenv`, `openai` (OpenRouter is OpenAI-compatible).
