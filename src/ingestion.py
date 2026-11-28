
from src.document_loader import load_documents
from src.chunking import chunk_text
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore


class DocumentIngestion:

    def __init__(self):

        self.embedding_model = EmbeddingModel()
        self.vector_store = VectorStore()

    def process_documents(self, uploaded_files):

        documents = load_documents(uploaded_files)

        all_chunks = []
        all_metadatas = []

        for document in documents:

            chunks = chunk_text(document["content"])

            for index, chunk in enumerate(chunks):

                all_chunks.append(chunk)

                all_metadatas.append({
                    "source": document["filename"],
                    "chunk_id": index
                })

        if not all_chunks:
            print("No document chunks found.")
            return

        embeddings = self.embedding_model.generate_embeddings(
            all_chunks
        )

        self.vector_store.add_documents(
            chunks=all_chunks,
            embeddings=embeddings,
            metadatas=all_metadatas
        )

        print("Document ingestion completed!")
