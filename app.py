import streamlit as st

from src.ingestion import DocumentIngestion
from src.search import SemanticSearch
from src.vector_store import VectorStore


st.set_page_config(
    page_title="Semantic Search Engine",
    page_icon="🔍",
    layout="wide"
)


@st.cache_resource
def get_ingestion():
    return DocumentIngestion()


@st.cache_resource
def get_search_engine():
    return SemanticSearch()


@st.cache_resource
def get_vector_store():
    return VectorStore()


ingestion = get_ingestion()
search_engine = get_search_engine()
vector_store = get_vector_store()


st.title("🔍 Semantic Search Engine")

st.write(
    "Upload documents and search their contents "
    "using natural language."
)


# --------------------------------
# Document Upload
# --------------------------------

st.header("1. Upload Documents")

uploaded_files = st.file_uploader(
    "Choose text files",
    type=["txt"],
    accept_multiple_files=True
)

if st.button(
    "Process Documents",
    disabled=not uploaded_files
):
    with st.spinner("Processing documents..."):
        ingestion.process_documents(uploaded_files)

    st.success("Documents processed successfully!")


# --------------------------------
# Search Configuration
# --------------------------------

st.header("2. Search Documents")

query = st.text_input(
    "Enter your search query",
    placeholder="Example: How do neural networks work?"
)

top_k = st.slider(
    "Number of results (Top-K)",
    min_value=1,
    max_value=10,
    value=3
)


# --------------------------------
# Metadata Filtering
# --------------------------------

all_data = vector_store.collection.get(
    include=["metadatas"]
)

metadatas = all_data["metadatas"] or []

sources = sorted({
    metadata["source"]
    for metadata in metadatas
})

selected_source = st.selectbox(
    "Filter by document",
    ["All Documents"] + sources
)


# --------------------------------
# Search Button
# --------------------------------

if st.button("Search"):
    if not query.strip():
        st.warning("Please enter a search query.")

    elif vector_store.collection.count() == 0:
        st.warning("Please upload and process documents first.")

    else:
        with st.spinner("Searching documents..."):

            source_filter = (
                None
                if selected_source == "All Documents"
                else selected_source
            )

            results = search_engine.search_documents(
                query=query,
                top_k=top_k,
                source=source_filter
            )

        st.subheader("Search Results")

        documents = results["documents"][0]
        result_metadata = results["metadatas"][0]
        distances = results["distances"][0]

        if not documents:
            st.info("No matching documents found.")

        else:
            for i, document in enumerate(documents):

                similarity = 1 - distances[i]

                with st.container(border=True):

                    st.markdown(f"### Result {i + 1}")

                    st.write(document)

                    st.caption(
                        f"Source: {result_metadata[i]['source']}"
                    )

                    st.metric(
                        "Cosine Similarity",
                        f"{similarity:.4f}"
                    )