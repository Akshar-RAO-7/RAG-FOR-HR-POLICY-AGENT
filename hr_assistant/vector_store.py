'''step 4 :store chunk embeddings in FAISS so we can search them '''

import os 
from langchain_community.vectorstores import FAISS

from hr_assistant import config
from hr_assistant.embedding import get_embeddings


## building_vector_store 

def build_vector_store(chunks):
    '''Embed every chunk and build a searchable FAISS index in memoey'''
    embedding_model = get_embeddings()
    return FAISS.from_documents(chunks,embedding_model)

## SAVE A VECTOR STORE 

def save_vector_store(vectore_store, path : str = config.vector_store_path) -> None:
    ''' save the FAISS index to dissk so we dont to rebuild every time '''
    vectore_store.save_local(path)


def load_vector_store(path : str = config.vector_store_path):
    '''load the previously saved FAISS index from disk'''
    embedding_model = get_embeddings()

    return FAISS.load_local(path,embedding_model, allow_dangerous_deserialization=True)


def get_retriever(vector_store,k: int = config.TOP_K_RESULTS):
    '''turn a vector into a retriver that return the top k maching chunks'''
    return vector_store.as_retriever(search_kwargs={"k":k})


def vector_store_exists(path: str = config.vector_store_path) -> bool:
    '''Return whether a previously saved FAISS index exists at path.'''
    return os.path.isdir(path)
