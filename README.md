# PolyRAG 🚀

A production-grade Retrieval-Augmented Generation (RAG) system with multi-retrieval strategies, evaluation metrics, and explainable outputs.

## 🎯 Features

- **Multi-Retrieval**: Semantic (vector) + Keyword (BM25) + Hybrid ranking
- **Explainable**: Every retrieval shows which retriever surfaced which chunk and why
- **Evaluation Layer**: Offline RAG metrics (Recall@K, MRR, MAP, faithfulness)
- **Production Ready**: Type-safe, config-driven, swappable components
- **Modern Stack**: FastAPI + Pydantic v2 + Next.js + shadcn/ui

## 🏗️ Architecture

```
PolyRAG/
├── backend/
│   ├── api/          # FastAPI endpoints
│   ├── retrieval/    # Semantic, keyword, hybrid retrievers
│   ├── ranking/      # Re-ranking logic
│   ├── context/      # Context graph (future)
│   ├── evaluation/   # RAG metrics
│   ├── ingestion/    # Document processing
│   ├── models/       # Pydantic schemas
│   └── db/           # Database layer
└── frontend/
    └── app/          # Next.js App Router
```

## 🚀 Quick Start

### Backend

```bash
# Install dependencies
pip install -r requirements.txt

# Copy environment variables
cp .env.example .env

# Run the API
uvicorn backend.main:app --reload
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

## 📊 Retrieval Strategies

1. **Semantic Search**: Vector embeddings + cosine similarity
2. **Keyword Search**: BM25 algorithm with proper tokenization
3. **Hybrid Ranking**: Weighted score fusion + re-ranking

## 🧪 Evaluation Metrics

- Recall@K, Precision@K
- Mean Reciprocal Rank (MRR)
- Mean Average Precision (MAP)
- Context overlap
- Faithfulness (LLM-as-judge)
- Hallucination detection

## 🔧 Configuration

All settings in `.env` or via environment variables. See `.env.example`.

## 📝 Development

Built commit-by-commit with clear separation of concerns.

## 📄 License

MIT

