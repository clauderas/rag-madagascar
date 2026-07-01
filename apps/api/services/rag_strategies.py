from abc import ABC, abstractmethod
from typing import List
from apps.api.domain.entities import Query, RAGAnswer, RetrievedDocument
from apps.api.repositories.interfaces import VectorStoreRepository, LLMGateway

CONFIDENCE_THRESHOLD = 0.55

SYSTEM_PROMPTS = {
    "agriculture": "Tu es expert en agriculture et securite alimentaire a Madagascar. Reponds UNIQUEMENT depuis les documents fournis. Cite tes sources. Si absent, dis-le clairement.",
    "energie":     "Tu es expert en energie et electrification rurale a Madagascar. Reponds UNIQUEMENT depuis les documents fournis. Cite tes sources. Si absent, dis-le clairement.",
    "foret":       "Tu es expert en forets et biodiversite a Madagascar. Reponds UNIQUEMENT depuis les documents fournis. Cite tes sources. Si absent, dis-le clairement.",
    "eau":         "Tu es expert en eau et assainissement a Madagascar. Reponds UNIQUEMENT depuis les documents fournis. Cite tes sources. Si absent, dis-le clairement.",
}
SYSTEM_PROMPT_GENERAL = "Tu es expert en developpement durable a Madagascar. Reponds UNIQUEMENT depuis les documents fournis. Cite tes sources. Si absent, dis-le clairement."


def _build_prompt(question: str, sources: List[RetrievedDocument]) -> str:
    ctx = "\n\n".join(
        f"[Doc {i+1} | {r.document.domain.value} | {r.document.source} | score={r.score:.2f}]\n{r.document.text}"
        for i, r in enumerate(sources)
    )
    return f"DOCUMENTS :\n{ctx}\n\nQUESTION : {question}\n\nREPONSE :"


class RAGStrategy(ABC):
    name: str = "base"

    def __init__(self, vector_store: VectorStoreRepository, llm: LLMGateway):
        self.vector_store = vector_store
        self.llm          = llm

    @abstractmethod
    def answer(self, query: Query) -> RAGAnswer: ...


class NaiveRAGStrategy(RAGStrategy):
    name = "naive"

    def answer(self, query: Query) -> RAGAnswer:
        sources = self.vector_store.search(query.text, domain=None, top_k=query.top_k)
        answer  = self.llm.generate(SYSTEM_PROMPT_GENERAL, _build_prompt(query.text, sources)) \
                  if sources else "Aucun document pertinent trouve."
        return RAGAnswer(query=query, answer_text=answer, sources=sources,
                         domain_detected=None, strategy_used=self.name)


class MultiIndexRAGStrategy(RAGStrategy):
    name = "multi_index"

    def answer(self, query: Query) -> RAGAnswer:
        domain  = query.domain or self.vector_store.detect_best_domain(query.text)
        sources = self.vector_store.search(query.text, domain=domain, top_k=query.top_k)
        avg     = sum(s.score for s in sources) / len(sources) if sources else 0

        if avg < CONFIDENCE_THRESHOLD:
            cross = self.vector_store.search(query.text, domain=None, top_k=query.top_k)
            seen  = {s.document.id: s for s in sources}
            for s in cross:
                if s.document.id not in seen or s.score > seen[s.document.id].score:
                    seen[s.document.id] = s
            sources = sorted(seen.values(), key=lambda x: x.score, reverse=True)[:query.top_k]

        sp     = SYSTEM_PROMPTS.get(domain.value if domain else "", SYSTEM_PROMPT_GENERAL)
        answer = self.llm.generate(sp, _build_prompt(query.text, sources))
        return RAGAnswer(query=query, answer_text=answer, sources=sources,
                         domain_detected=domain, strategy_used=self.name)


class SelfRAGStrategy(RAGStrategy):
    name = "self_rag"

    def answer(self, query: Query) -> RAGAnswer:
        domain  = query.domain or self.vector_store.detect_best_domain(query.text)
        sources = self.vector_store.search(query.text, domain=domain, top_k=query.top_k)
        avg     = sum(s.score for s in sources) / len(sources) if sources else 0

        if avg < CONFIDENCE_THRESHOLD:
            sources = self.vector_store.search(query.text, domain=None, top_k=query.top_k)
            avg     = sum(s.score for s in sources) / len(sources) if sources else 0

        if not sources or avg < CONFIDENCE_THRESHOLD:
            answer = f"Informations insuffisantes pour repondre avec fiabilite. (score={avg:.2f})"
        else:
            sp     = SYSTEM_PROMPTS.get(domain.value if domain else "", SYSTEM_PROMPT_GENERAL)
            answer = self.llm.generate(sp, _build_prompt(query.text, sources))

        return RAGAnswer(query=query, answer_text=answer, sources=sources,
                         domain_detected=domain, strategy_used=self.name)
