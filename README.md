# NeuroRoute: Self-Optimizing AI Inference Architecture

NeuroRoute is a full-stack adaptive AI inference system that dynamically constructs its own computational DAG for every incoming query—balancing latency, cost, and accuracy instead of routing every prompt through a single fixed large model.

## Architecture Pipeline

```
Input (Text / Image / Audio)
  └─> Complexity Estimator (V1 Rule-Based or V2 Sentence-Embeddings + Sklearn)
        └─> NetworkX DAG Graph Generator (Nodes + Compute Budgets + Reasons)
              └─> Topological Executor (Vision/Audio -> Tool -> FAISS RAG -> Small/Medium/Large -> Verifier)
                    └─> Multi-Signal Confidence Check
                          ├─ confidence >= threshold OR budget exhausted ──> Output + SQLite Log
                          └─ confidence < threshold ──> Automatic Escalation (Tier 1 -> Tier 2 -> Tier 3)
```

### Computational Nodes
- **Small Model**: Fast, low-cost tier (`gemini-2.5-flash-lite` / `llama-3.1-8b-instant` or simulated ~105–195 ms in MOCK mode).
- **Medium Model**: Balanced reasoning paired with RAG (`gemini-2.5-flash` / `llama-3.3-70b-versatile` or ~410–680 ms in MOCK mode).
- **Large Model**: Deep reasoning tier (`gemini-2.5-pro` / `llama-3.3-70b-versatile` or ~1100–1850 ms in MOCK mode).
- **Verifier Model**: Independent critic checking candidate responses against RAG/tool outputs and returning an agreement score (0–1).
- **RAG Retrieval Node**: Local FAISS `IndexFlatIP` + `sentence-transformers` (`all-MiniLM-L6-v2`) over a 44-document knowledge base (Health, Finance/Legal, Science, Tech).
- **Tool Node**: AST-whitelisted safe arithmetic evaluator and multi-domain unit converter.
- **Vision & Audio Preprocessors**: Multimodal preprocessing for attached images or audio clips.

## Setup & Installation

### 1. Environment Variables (`.env`)
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Add `GEMINI_API_KEY` (and optionally `GROQ_API_KEY`) to run in **REAL API mode** with measured latency, token counts, and costs. If no API keys are provided, NeuroRoute automatically runs in **MOCK mode** offline.

### 2. Backend (Python + FastAPI)
```bash
pip install -r backend/requirements.txt
python -m backend.data.seed_data
uvicorn backend.main:app --reload --port 8000
```

### 3. Frontend (React + Vite + Tailwind)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

## Running Tests
```bash
python -m pytest backend/tests/test_neuroroute.py -v
```

## Key Features
- **Live Router**: Real-time SSE streaming graph (React Flow) where active nodes animate, unused models appear greyed out, and clicking any node reveals its reason, latency, tokens, cost, and output snippet.
- **Automatic Escalation**: Low confidence automatically escalates (`Tier 1 -> Tier 2 -> Tier 3`) until threshold or global budgets are reached.
- **Benchmark Dashboard**: Compares NeuroRoute vs a fixed Large-model pipeline across 100 queries (easy, moderate, hard, high-risk) with Recharts visualizations.
- **Run History & Self-Optimization**: Persists every run in SQLite and retrains the V2 estimator (`POST /api/retrain`) by promoting escalated runs to harder labels.
