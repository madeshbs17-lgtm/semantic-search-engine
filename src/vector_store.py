import chromadb


class VectorStore:
    def __init__(self, persist_directory="./chroma_db"):
        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        self.collection = self.client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )

    def add_documents(self, chunks, embeddings, metadatas):
        ids = [
            f"{metadata['source']}_chunk_{metadata['chunk_id']}"
            for metadata in metadatas
        ]

        self.collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

        print(f"Successfully stored {len(chunks)} chunks!")

    def search(self, query_embedding, top_k=3, source=None):
        query_filter = None

        if source:
            query_filter = {"source": source}

        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=top_k,
            where=query_filter,
            include=["documents", "metadatas", "distances"]
        )

        return results