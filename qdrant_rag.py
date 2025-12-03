import os
from dataclasses import dataclass
from typing import List

from qdrant_client import QdrantClient
from openai import OpenAI  # nouveau SDK OpenAI


EMBEDDING_MODEL = "text-embedding-3-large"


@dataclass
class RetrievedChunk:
    text: str
    score: float


class QdrantRAG:
    """
    RAG basé sur Qdrant avec des embeddings OpenAI text-embedding-3-large.
    On part du principe que:
      - la collection Qdrant est déjà créée
      - les vecteurs sont déjà indexés avec ce même modèle
      - le payload contient un champ 'text' (ou à adapter)
    """

    def __init__(
        self,
        collection_name: str,
        host: str | None = None,
        port: int | None = None,
        text_field: str = "text",  # champ qui contient le texte dans le payload
    ):
        self.collection_name = collection_name
        self.host = host or os.getenv("QDRANT_HOST", "localhost")
        self.port = port or int(os.getenv("QDRANT_PORT", "6333"))
        self.text_field = text_field

        self.client = QdrantClient(host=self.host, port=self.port)
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY n'est pas défini dans le .env")

    def embed(self, text: str) -> list[float]:
        """
        Crée un embedding avec le même modèle que celui utilisé pour indexer Qdrant.
        """
        response = self.openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=text,
        )
        # text-embedding-3-large renvoie un embedding dans response.data[0].embedding
        return response.data[0].embedding

    def retrieve(self, query: str, limit: int = 3) -> List[RetrievedChunk]:
        """
        Cherche les `limit` passages les plus proches dans Qdrant pour la requête.
        """
        query_vector = self.embed(query)

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
        ).points

        chunks: List[RetrievedChunk] = []
        for r in results:
            payload = r.payload or {}
            text = payload.get(self.text_field, "")
            chunks.append(RetrievedChunk(text=text, score=float(r.score)))

        return chunks
