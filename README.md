# RAG Madagascar v2

Système Agentic RAG multi-domaine pour le développement durable à Madagascar.

## Structure

```
rag_madagascar_v2/
├── apps/
│   └── api/
│       ├── domain/          — Entités métier pures
│       ├── repositories/    — Interfaces abstraites (Repository Pattern)
│       ├── infrastructure/  — ChromaDB + Groq (implémentations concrètes)
│       ├── services/        — 3 stratégies RAG (Strategy Pattern)
│       └── dependencies.py  — Injection de dépendances
├── demo/
│   └── comparateur_strategies.py  — Interface Streamlit
├── .env.example
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
cp .env.example .env
# Edite .env et ajoute ta cle GROQ_API_KEY
```

## Lancer le comparateur Streamlit

```bash
# IMPORTANT : depuis la racine rag_madagascar_v2/
cd rag_madagascar_v2
streamlit run demo/comparateur_strategies.py
```

## Modèles Groq actifs (juillet 2026)

- Léger : `openai/gpt-oss-20b`
- Puissant : `openai/gpt-oss-120b`

Les modèles `llama3-8b-8192` et `llama3-70b-8192` sont décommissionnés.
