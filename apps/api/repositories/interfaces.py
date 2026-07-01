from abc import ABC, abstractmethod
from typing import List, Optional
from apps.api.domain.entities import Document, RetrievedDocument, Domain


class VectorStoreRepository(ABC):

    @abstractmethod
    def add_document(self, document: Document) -> None: ...

    @abstractmethod
    def add_documents_batch(self, documents: List[Document]) -> None: ...

    @abstractmethod
    def search(self, query_text: str, domain: Optional[Domain] = None,
               top_k: int = 3) -> List[RetrievedDocument]: ...

    @abstractmethod
    def detect_best_domain(self, query_text: str) -> Optional[Domain]: ...

    @abstractmethod
    def count_documents(self, domain: Optional[Domain] = None) -> int: ...

    @abstractmethod
    def available_domains(self) -> List[Domain]: ...


class LLMGateway(ABC):

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str,
                 temperature: float = 0.1, max_tokens: int = 600) -> str: ...
