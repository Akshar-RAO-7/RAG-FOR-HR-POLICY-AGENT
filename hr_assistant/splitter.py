from langchain_text_splitters import RecursiveCharacterTextSplitter
from hr_assistant.logger import get_logger

logger = get_logger(__name__)

def split_into_chunks(documents, chunk_size: int = 500, chunk_overlap: int = 50):
    """Split loaded documents into smaller chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    logger.info("Split document(s) into %d chunk(s)", len(chunks))
    return chunks