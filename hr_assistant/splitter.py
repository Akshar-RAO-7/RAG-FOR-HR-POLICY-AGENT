from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_into_chunks(documents, chunk_size: int = 500, chunk_overlap: int = 50):
    """Split loaded documents into smaller chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)