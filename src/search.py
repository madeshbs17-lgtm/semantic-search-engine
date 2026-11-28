
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore


class SemanticSearch:

    def __init__(self):

        self.embedding_model = EmbeddingModel()
        self.vector_store = VectorStore()

    def search_documents(self, query, top_k=3, source=None):

        query_embedding = self.embedding_model.generate_embeddings(
            [query]
        )[0]

        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            source=source
        )

        return results
