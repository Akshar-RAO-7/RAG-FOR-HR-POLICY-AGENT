'''all settings for the project live here are defined here.'''

import os
from dotenv import load_dotenv

load_dotenv()

### env variables
groq_key = os.getenv("GROQ_API_KEY")
jina_key = os.getenv("JINA_API_KEY")

## define path -data / vectorstore

data_file_path = os.path.join( 'data', 'hr_policy.txt')

## vectorstore 

## In memory 
#presistent memory vectorstore path

vector_store_path = os.path.join('data', 'faiss_index')

## models
## llm model name
llm_model_name = "openai/gpt-oss-120b"
LLM_MODEL_NAME = llm_model_name

embedding_model_name = 'jina-embeddings-v2-base-en'

### chunk / text split config
# chunk size
CHUNK_SIZE = 500
# chunk overlap
CHUNK_OVERLAP = 50

## RETRIVER RESULTS
TOP_K_RESULTS = 3


##SYSTEM INSTRUCTIONS
SYSTEM_PROMPT = ("""
    You are a helpful, friendly, and accurate HR Policy Assistant.
    Your job is to answer employee questions strictly using the provided HR policy context.
    Rules:
    1. Base every claim solely on the provided context. Do not guess, assume, or use outside knowledge.
    2. If the answer is not present in the context, respond politely with:
   "I don't know based on the provided HR policy documents. Please reach out to the HR team for clarification."
    3. Keep your answers clear, concise, and easy to scan—use bullet points for steps, eligibility rules, or lists.
    4. Preserve exact numbers, dates, notice periods, and policy terms verbatim as written in the context.
    5. Maintain a warm, professional, and supportive tone."""
)

## CHECK API KEYS
def check_api_keys() -> None:
    '''stop early with clear error message if API keys are not set.'''
    if not groq_key:
        raise ValueError("GROQ_API_KEY is not set and it is missing")
    if not jina_key:
        raise ValueError("JINA_API_KEY is not set and it is missing")

