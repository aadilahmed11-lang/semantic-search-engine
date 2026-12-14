
import tempfile
from pathlib import Path

import streamlit as st

from semantic_search.pipeline import SemanticSearchPipeline


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Semantic Search Engine",
    page_icon="🔎",
    layout="wide"
)

st.title("🔎 Semantic Search Engine")

st.write(
    "Upload your documents and search their contents "
    "using natural language."
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "pipeline" not in st.session_state:
    st.session_state.pipeline = None

if "index_ready" not in st.session_state:
    st.session_state.index_ready = False

if "statistics" not in st.session_state:
    st.session_state.statistics = None


# --------------------------------------------------
# SIDEBAR: DOCUMENT UPLOAD AND INDEXING
# --------------------------------------------------

with st.sidebar:

    st.header("Document Management")

    uploaded_files = st.file_uploader(
        "Upload text documents",
        type=["txt"],
        accept_multiple_files=True,
        help="You can upload multiple TXT files."
    )

    if uploaded_files:

        st.write(f"Selected files: {len(uploaded_files)}")

        for file in uploaded_files:
            st.caption(f"📄 {file.name}")

    if st.button("Build Search Index", use_container_width=True):

        if not uploaded_files:

            st.warning("Please upload at least one TXT file.")

        else:

            try:

                with st.spinner(
                    "Loading documents, generating embeddings "
                    "and building FAISS index..."
                ):

                    with tempfile.TemporaryDirectory() as temp_dir:

                        temp_path = Path(temp_dir)

                        for index, uploaded_file in enumerate(uploaded_files):

                            safe_name = Path(uploaded_file.name).name

                            destination = (
                                temp_path / f"{index}_{safe_name}"
                            )

                            destination.write_bytes(
                                uploaded_file.getvalue()
                            )

                        pipeline = SemanticSearchPipeline(top_k=5)

                        statistics = pipeline.build_index(
                            documents_dir=temp_path
                        )

                st.session_state.pipeline = pipeline
                st.session_state.statistics = statistics
                st.session_state.index_ready = True

                st.success("Search index created successfully!")

            except Exception as error:

                st.session_state.pipeline = None
                st.session_state.statistics = None
                st.session_state.index_ready = False

                st.error(f"Indexing failed: {error}")


# --------------------------------------------------
# MAIN SEARCH SECTION
# --------------------------------------------------

st.header("Search Documents")

if not st.session_state.index_ready:

    st.info(
        "Upload TXT documents and click Build Search Index "
        "to begin searching."
    )

else:

    statistics = st.session_state.statistics

    # INDEX STATISTICS

    col1, col2, col3 = st.columns(3)

    col1.metric("Documents", statistics["documents"])
    col2.metric("Chunks", statistics["chunks"])
    col3.metric("Vectors", statistics["vectors"])

    st.divider()

    # SEARCH INPUT

    query = st.text_input(
        "Enter your search query",
        placeholder="Example: How can an LLM use external knowledge?"
    )

    top_k = st.slider(
        "Number of results",
        min_value=1,
        max_value=10,
        value=5
    )

    # SEARCH BUTTON

    if st.button("Search", type="primary"):

        if not query.strip():

            st.warning("Please enter a search query.")

        else:

            with st.spinner("Searching documents..."):

                results = st.session_state.pipeline.search(
                    query=query,
                    top_k=top_k
                )

            st.subheader("Search Results")

            if not results:

                st.warning("No results found.")

            else:

                st.success(f"Found {len(results)} results.")

                # DISPLAY RANKED RESULTS

                for rank, (document, score) in enumerate(
                    results,
                    start=1
                ):

                    with st.container(border=True):

                        st.markdown(f"### Result {rank}")

                        col1, col2 = st.columns(2)

                        col1.write(
                            f"**Source:** "
                            f"{document.metadata['filename']}"
                        )

                        col2.write(
                            f"**Similarity:** {score:.4f}"
                        )

                        # Similarity score visualization
                        st.progress(
                            max(0.0, min(1.0, float(score))),
                            text=f"Similarity score: {score:.4f}"
                        )

                        st.write(document.content)

                        st.caption(
                            f"Chunk index: "
                            f"{document.metadata['chunk_index']}"
                        )

                # --------------------------------------
                # RETRIEVAL DIAGNOSTICS
                # --------------------------------------

                with st.expander("View Retrieval Diagnostics"):

                    st.write("Original query:", query)

                    st.write(
                        "Number of retrieved results:",
                        len(results)
                    )

                    st.write("Similarity scores by document:")

                    for document, score in results:

                        st.write({
                            "filename": document.metadata["filename"],
                            "chunk_index": document.metadata["chunk_index"],
                            "similarity_score": round(float(score), 4),
                            "content": document.content
                        })

                    st.caption(
                        "Similarity scores measure vector similarity, "
                        "not the probability that a result is correct."
                    )
