'''step 1: read the raw document form yhe data folder.'''

from langchain_community.document_loaders import TextLoader
from hr_assistant import config

def load_document(file_path: str = config.data_file_path) -> str:
    '''load the document from the data folder and return the content as a string.'''
    loader = TextLoader(file_path,encoding='utf-8')
    return loader.load()
