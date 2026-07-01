import os
from functools import lru_cache
from apps.api.repositories.interfaces import VectorStoreRepository, LLMGateway
from apps.api.infrastructure.chromadb_vectorstore import ChromaDBVectorStore
from apps.api.infrastructure.groq_gateway import GroqLLMGateway
from apps.api.services.rag_service import RAGService
from apps.api.services.rag_strategies import (
    RAGStrategy, NaiveRAGStrategy, MultiIndexRAGStrategy, SelfRAGStrategy
)


@lru_cache()
def get_vector_store() -> VectorStoreRepository:
    return ChromaDBVectorStore(
        persist_directory=os.getenv("CHROMA_PATH", "./chroma_data")
    )


@lru_cache()
def get_llm_gateway() -> LLMGateway:
    return GroqLLMGateway(
        api_key=os.getenv("GROQ_API_KEY", ""),
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    )


def get_strategy_by_name(name: str) -> RAGStrategy:
    vs  = get_vector_store()
    llm = get_llm_gateway()
    strategies = {
        "naive":       NaiveRAGStrategy,
        "multi_index": MultiIndexRAGStrategy,
        "self_rag":    SelfRAGStrategy,
    }
    cls = strategies.get(name, MultiIndexRAGStrategy)
    return cls(vs, llm)


def get_rag_service() -> RAGService:
    return RAGService(strategy=get_strategy_by_name("multi_index"))
