from typing import Optional
from apps.api.domain.entities import Query, RAGAnswer, Domain
from apps.api.services.rag_strategies import RAGStrategy


class RAGService:

    def __init__(self, strategy: RAGStrategy):
        self.strategy = strategy

    def ask(self, question: str, domain: Optional[Domain] = None,
            top_k: int = 3) -> RAGAnswer:
        query = Query(text=question, domain=domain, top_k=top_k)
        return self.strategy.answer(query)

    def switch_strategy(self, new_strategy: RAGStrategy) -> None:
        self.strategy = new_strategy
