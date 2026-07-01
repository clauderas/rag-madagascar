from typing import List, Optional
import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer
from apps.api.repositories.interfaces import VectorStoreRepository
from apps.api.domain.entities import Document, RetrievedDocument, Domain, Language


class ChromaDBVectorStore(VectorStoreRepository):
    MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(self, persist_directory: str = "./chroma_data"):
        print(f"[VectorStore] Chargement modele embedding...")
        self.model = SentenceTransformer(self.MODEL_NAME)
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collections = {}
        print("[VectorStore] Pret.")

    def _get_collection(self, domain: Domain):
        key = domain.value if isinstance(domain, Domain) else domain
        if key not in self.collections:
            self.collections[key] = self.client.get_or_create_collection(
                name=f"madagascar_{key}",
                metadata={"hnsw:space": "cosine"}
            )
        return self.collections[key]

    def add_document(self, document: Document) -> None:
        self.add_documents_batch([document])

    def add_documents_batch(self, documents: List[Document]) -> None:
        by_domain = {}
        for doc in documents:
            by_domain.setdefault(doc.domain, []).append(doc)
        for domain, docs in by_domain.items():
            col = self._get_collection(domain)
            texts = [d.text for d in docs]
            embeddings = self.model.encode(texts, show_progress_bar=False).tolist()
            ids = [d.id or f"{domain.value}_{i}_{abs(hash(d.text)) % 100000}"
                   for i, d in enumerate(docs)]
            metas = [{"source": d.source, "lang": d.lang.value, "domain": domain.value}
                     for d in docs]
            col.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metas)
            print(f"[VectorStore] {len(docs)} docs -> '{domain.value}'")

    def search(self, query_text: str, domain: Optional[Domain] = None,
               top_k: int = 3) -> List[RetrievedDocument]:
        q_emb = self.model.encode(query_text).tolist()
        domains = [domain] if domain else self.available_domains()
        results = []
        for d in domains:
            key = d.value if isinstance(d, Domain) else d
            try:
                col = self._get_collection(Domain(key))
            except Exception:
                continue
            if col.count() == 0:
                continue
            r = col.query(query_embeddings=[q_emb],
                          n_results=min(top_k, col.count()))
            for i in range(len(r["ids"][0])):
                meta = r["metadatas"][0][i]
                score = 1 - r["distances"][0][i]
                doc = Document(
                    text=r["documents"][0][i],
                    domain=Domain(meta["domain"]),
                    source=meta["source"],
                    lang=Language(meta.get("lang", "fr")),
                    id=r["ids"][0][i]
                )
                results.append(RetrievedDocument(document=doc, score=score))
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]

    def detect_best_domain(self, query_text: str) -> Optional[Domain]:
        q_emb = self.model.encode(query_text).tolist()
        best_domain, best_score = None, -1.0
        for domain in self.available_domains():
            col = self.collections.get(domain.value)
            if not col or col.count() == 0:
                continue
            r = col.query(query_embeddings=[q_emb],
                          n_results=min(3, col.count()))
            avg = sum(1 - d for d in r["distances"][0]) / len(r["distances"][0])
            if avg > best_score:
                best_score = avg
                best_domain = domain
        return best_domain

    def count_documents(self, domain: Optional[Domain] = None) -> int:
        if domain:
            col = self.collections.get(domain.value)
            return col.count() if col else 0
        return sum(c.count() for c in self.collections.values())

    def available_domains(self) -> List[Domain]:
        return [Domain(k) for k in self.collections.keys()]
