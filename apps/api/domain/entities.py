from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional
from datetime import datetime


class Domain(str, Enum):
    AGRICULTURE = "agriculture"
    ENERGIE     = "energie"
    FORET       = "foret"
    EAU         = "eau"


class Language(str, Enum):
    FRENCH   = "fr"
    ENGLISH  = "en"
    MALAGASY = "mg"
    UNKNOWN  = "unknown"


@dataclass(frozen=True)
class Document:
    text: str
    domain: Domain
    source: str
    lang: Language
    id: Optional[str]        = None
    page: Optional[int]      = None
    chunk_index: Optional[int] = None


@dataclass(frozen=True)
class RetrievedDocument:
    document: Document
    score: float

    def is_relevant(self, threshold: float = 0.5) -> bool:
        return self.score >= threshold


@dataclass
class Query:
    text: str
    domain: Optional[Domain]   = None
    top_k: int                 = 3
    preferred_lang: Optional[Language] = None
    timestamp: datetime        = field(default_factory=datetime.utcnow)


@dataclass
class RAGAnswer:
    query: Query
    answer_text: str
    sources: List[RetrievedDocument]
    domain_detected: Optional[Domain]
    strategy_used: str

    @property
    def confidence(self) -> float:
        if not self.sources:
            return 0.0
        return sum(s.score for s in self.sources) / len(self.sources)

    @property
    def has_sufficient_evidence(self) -> bool:
        return self.confidence >= 0.5 and len(self.sources) > 0
