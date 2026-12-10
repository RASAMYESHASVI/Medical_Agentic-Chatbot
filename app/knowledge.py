
from functools import lru_cache
from pinecone import Pinecone, DenseVectorQuery
from app.config import settings
import ollama


NAMESPACE = "medical"


@lru_cache()
def clients():
    if not settings.pinecone_api_key:
        raise ValueError("Pinecone API key must be set.")

    return Pinecone(api_key=settings.pinecone_api_key)


def ensure_index():
    pc = clients()

    if not pc.has_index(settings.pinecone_index):
        raise ValueError(
            f"Pinecone index '{settings.pinecone_index}' does not exist."
        )

    return pc.Index(settings.pinecone_index)


def embed(texts, is_query=False):
    prefix = "search_query: " if is_query else "search_document: "

    response = ollama.embed(
        model="nomic-embed-text",
        input=[prefix + text for text in texts]
    )

    return response.embeddings


def search_kb(query, top_k=5):
    index = ensure_index()

    vector = embed([query], is_query=True)[0]

    result = index.documents.search(
        namespace=NAMESPACE,
        top_k=top_k,
        score_by=[
            DenseVectorQuery(
                field="vector",
                values=vector
            )
        ],
        include_fields=["chunk_text", "page", "file"]
    )

    return [
        {
            'page': m.get('page'),
            'text': m.get('chunk_text', ''),
            'score': round(m.score, 3),
            'source': 'Gale Encyclopedia (2002)'
        }
        for m in result.matches
        if m.score >= 0.30
    ]
