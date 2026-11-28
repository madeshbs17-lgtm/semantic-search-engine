
from pathlib import Path


def load_documents(uploaded_files):

    documents = []

    for file in uploaded_files:

        content = file.read().decode("utf-8")

        documents.append({
            "filename": file.name,
            "content": content
        })

    return documents
