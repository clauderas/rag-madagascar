from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from apps.api.dependencies import get_vector_store


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[API] Demarrage...")
    get_vector_store()
    print("[API] Pret.")
    yield
    print("[API] Arret.")


app = FastAPI(
    title="RAG Madagascar API",
    description="Agentic RAG multi-domaine — developpement durable Madagascar",
    version="2.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health():
    vs = get_vector_store()
    return {
        "status": "ok",
        "documents": vs.count_documents(),
        "domains":   [d.value for d in vs.available_domains()]
    }
