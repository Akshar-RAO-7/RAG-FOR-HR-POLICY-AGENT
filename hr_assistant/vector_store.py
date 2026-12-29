'''step 4 :store chunk embeddings in FAISS so we can search them '''

import os 
from langchain_community.vectorstores import FAISS

from hr_assistant import config
from hr_assistant.embedding import get_embeddings
from hr_assistant.logger import get_logger

logger = get_logger(__name__)

## building_vector_store 

def build_vector_store(chunks):
    '''Embed every chunk and build a searchable FAISS index in memoey'''
    logger.info(f"Building FAISS vector store from {len(chunks)} chunks...")
    embedding_model = get_embeddings()
    vector_store = FAISS.from_documents(chunks, embedding_model)
    logger.info("FAISS vector store built successfully.")
    return vector_store

## SAVE A VECTOR STORE 

def save_vector_store(vectore_store, path : str = config.vector_store_path) -> None:
    ''' save the FAISS index to dissk so we dont to rebuild every time '''
    logger.info(f"Saving FAISS vector store to '{path}'...")
    vectore_store.save_local(path)
    logger.info("FAISS vector store saved successfully.")


def load_vector_store(path : str = config.vector_store_path):
    '''load the previously saved FAISS index from disk'''
    logger.info(f"Loading FAISS vector store from '{path}'...")
    embedding_model = get_embeddings()
    vector_store = FAISS.load_local(path, embedding_model, allow_dangerous_deserialization=True)
    logger.info("FAISS vector store loaded successfully.")
    return vector_store


def get_retriever(vector_store, k: int = config.TOP_K_RESULTS):
    '''turn a vector into a retriver that return the top k maching chunks'''
    logger.info(f"Creating retriever with k={k}.")
    return vector_store.as_retriever(search_kwargs={"k": k})


def vector_store_exists(path: str = config.vector_store_path) -> bool:
    '''Return whether a previously saved FAISS index exists at path.'''
    exists = os.path.isdir(path)
    logger.info(f"Checking if vector store exists at '{path}': {exists}")
    return exists