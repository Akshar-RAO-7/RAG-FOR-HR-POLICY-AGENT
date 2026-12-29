"""Wires all the components together into one ready-to-use agent.

This is the single entry point that main.py (CLI) and app.py (Streamlit)
both call. Each step is handled by its own small module.
"""

from langchain_core.tools import tool

from hr_assistant import config
from hr_assistant.agent import create_hr_agent
from hr_assistant.document_loader import load_document
from hr_assistant.llm import get_llm
from hr_assistant.splitter import split_into_chunks

from hr_assistant.vector_store import (
    build_vector_store,
    get_retriever,
    load_vector_store,
    vector_store_exists,
)

from hr_assistant.logger import get_logger

logger = get_logger(__name__)


# data ingestion

def build_vector_store_for_document(file_path: str = config.data_file_path):
    """Load + split + embed the document,
    reusing the Qdrant Cloud collection if we have one."""
    if vector_store_exists():
        logger.info("Found an existing Qdrant Cloud collection, connecting to it (fast, no re-embedding).")
        return load_vector_store()

    logger.info("No Qdrant Cloud collection found, building one from scratch...")
    documents = load_document(file_path)
    chunks = split_into_chunks(documents)
    logger.info(f"Loaded '{file_path}' and split it into {len(chunks)} chunks.")

    vector_store = build_vector_store(chunks)
    logger.info("Vector store built and uploaded to Qdrant Cloud.")
    return vector_store


# data retrieval

def build_hr_assistant(file_path: str = config.data_file_path):
    """Build the full RAG agent, ready to answer questions."""
    logger.info(f"Building HR assistant for file: '{file_path}'...")
    config.check_api_keys()

    vector_store = build_vector_store_for_document(file_path)
    retriever = get_retriever(vector_store)

    @tool
    def search_hr_policy(query: str) -> str:
        """Search the HR policy document for relevant information."""
        logger.info(f"Tool 'search_hr_policy' called with query: '{query}'")
        docs = retriever.invoke(query)
        logger.info(f"Retrieved {len(docs)} relevant document chunk(s).")
        return "\n\n".join(doc.page_content for doc in docs)

    llm = get_llm()
    agent = create_hr_agent(llm, [search_hr_policy])
    logger.info("HR assistant agent built successfully.")

    return agent


def ask(agent, question: str) -> str:
    """Ask the agent a question and
    return its final answer as plain text."""
    logger.info(f"Invoking agent with question: '{question}'")
    response = agent.invoke({"messages": [{"role": "user", "content": question}]})
    answer = response["messages"][-1].content
    logger.info("Agent returned a response successfully.")
    return answer