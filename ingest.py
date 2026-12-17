from pathlib import Path

from qdrant_client import QdrantClient, models
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode

PDF_PATH = Path("company_policy_sample.pdf")
DB_PATH = "./qdrant_db"
COLLECTION_NAME = "company_policy"


def main() -> None:
    if not PDF_PATH.is_file():
        raise FileNotFoundError(
            f"Cannot find {PDF_PATH}. Put the PDF in the same folder as ingest.py."
        )

    print("1/5 Loading the sample policy PDF...")
    pages = PyPDFLoader(str(PDF_PATH)).load()
    if not pages:
        raise ValueError("No pages were read from the PDF.")

    print("2/5 Splitting the PDF into text chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
    )
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError("No text was extracted. Check that the PDF contains selectable text.")
    print(f"   Extracted {len(pages)} page(s) and created {len(chunks)} chunk(s).")

    print("3/5 Loading dense and sparse embedding models...")
    dense_embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    sparse_embeddings = FastEmbedSparse(
        model_name="Qdrant/bm25"
    )

    print("4/5 Creating the Qdrant collection and indexing documents...")
    client = QdrantClient(path=DB_PATH)
    try:
        # Never silently delete an existing collection or its data.
        if client.collection_exists(COLLECTION_NAME):
            raise RuntimeError(
                f"Collection '{COLLECTION_NAME}' already exists in {DB_PATH}. "
                "Nothing was deleted. To avoid duplicate indexing, stop here and "
                "use the existing collection in app.py."
            )

        vector_size = len(dense_embeddings.embed_query("dimension check"))
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "": models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "langchain-sparse": models.SparseVectorParams()
            },
        )

        vector_store = QdrantVectorStore(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding=dense_embeddings,
            sparse_embedding=sparse_embeddings,
            retrieval_mode=RetrievalMode.HYBRID,
        )
        vector_store.add_documents(chunks)

        count = client.count(
            collection_name=COLLECTION_NAME,
            exact=True,
        ).count
        print(f"5/5 Success: '{COLLECTION_NAME}' contains {count} indexed chunk(s).")
        print("Close this script, then start the app with: streamlit run app.py")
    finally:
        client.close()


if __name__ == "__main__":
    main()
