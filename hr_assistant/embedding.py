'''step 3:turn text into numbers using embeddings '''

from langchain_community.embeddings import JinaEmbeddings

from hr_assistant import config

def get_embeddings():
    '''get the embeddings for the document using JinaEmbeddings.'''
    return JinaEmbeddings(model_name=config.embedding_model_name)