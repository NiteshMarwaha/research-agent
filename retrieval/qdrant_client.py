"""AdvancedRetriever — semantic search against Qdrant, with a graceful
fallback chain: Qdrant -> BM25-only -> empty list (logged)."""

import logging
import os

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import Distance, VectorParams
from rank_bm25 import BM25Okapi

from llm.client import embed
from reliability.retry import retry

logger = logging.getLogger(__name__)

COLLECTION_NAME = os.environ.get("QDRANT_COLLECTION", "research_docs")

# text-embedding-3-small produces 1536-dimensional vectors. If you switch
# the embedding model in llm/client.py, update this to match, or the
# collection will be created with the wrong vector size.
EMBEDDING_DIM = 1536


class AdvancedRetriever:
    def __init__(self, top_k: int = 8, corpus: list[dict] | None = None):
        """corpus: list of {"text": str} used to build the BM25 fallback
        index. In production this would be the same corpus indexed in Qdrant.
        """
        self.top_k = top_k
        self.client = QdrantClient(
            url=os.environ.get("QDRANT_URL", "http://localhost:6333")
        )
        self._ensure_collection()

        self.corpus = corpus or []
        self._bm25 = None
        if self.corpus:
            tokenized = [doc["text"].split() for doc in self.corpus]
            self._bm25 = BM25Okapi(tokenized)

    def _collection_exists(self) -> bool:
        if hasattr(self.client, "collection_exists"):
            # qdrant-client >= 1.8 exposes this directly.
            return self.client.collection_exists(COLLECTION_NAME)
        try:
            # Older clients: no direct existence check, so ask for the
            # collection and treat a raised exception as "doesn't exist".
            self.client.get_collection(COLLECTION_NAME)
            return True
        except Exception:
            return False

    def _ensure_collection(self) -> None:
        """Create the Qdrant collection if it isn't there yet, so a fresh
        Qdrant instance doesn't error out on the very first search. If
        Qdrant itself is unreachable, log and move on — retrieve() already
        falls back to BM25/empty results in that case."""
        try:
            if not self._collection_exists():
                self.client.create_collection(
                    collection_name=COLLECTION_NAME,
                    vectors_config=VectorParams(
                        size=EMBEDDING_DIM, distance=Distance.COSINE
                    ),
                )
                logger.info(f"Created Qdrant collection '{COLLECTION_NAME}'")
        except Exception as e:
            logger.warning(
                f"Could not verify/create Qdrant collection '{COLLECTION_NAME}' "
                f"(Qdrant may be unreachable): {e}"
            )

    @retry(max_attempts=3, backoff=1.0)
    def _qdrant_search(self, query: str) -> list[dict]:
        vector = embed(query)

        if hasattr(self.client, "search"):
            # qdrant-client < 1.10 style
            hits = self.client.search(
                collection_name=COLLECTION_NAME, query_vector=vector, limit=self.top_k
            )
        else:
            # qdrant-client >= 1.10+ replaced .search() with .query_points(),
            # which returns a QueryResponse wrapping a .points list.
            response = self.client.query_points(
                collection_name=COLLECTION_NAME, query=vector, limit=self.top_k
            )
            hits = response.points

        return [{"text": h.payload.get("text", ""), "score": h.score} for h in hits]

    def _bm25_search(self, query: str) -> list[dict]:
        if self._bm25 is None or not self.corpus:
            return []
        scores = self._bm25.get_scores(query.split())
        ranked = sorted(
            zip(self.corpus, scores), key=lambda pair: pair[1], reverse=True
        )
        return [{"text": doc["text"], "score": score} for doc, score in ranked[: self.top_k]]

    def retrieve(self, query: str) -> list[dict]:
        try:
            return self._qdrant_search(query)
        except (UnexpectedResponse, ConnectionError, Exception) as e:
            logger.warning(f"Qdrant search failed, falling back to BM25: {e}")
            try:
                return self._bm25_search(query)
            except Exception as e2:
                logger.error(f"BM25 fallback also failed: {e2}")
                return []