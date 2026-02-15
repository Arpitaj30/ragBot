import os
from dotenv import load_dotenv

load_dotenv()

GENERATOR_MODEL = "llama2"           # Best generator model locally
EVALUATOR_MODEL = "llama2-7b"
# Embedding model
# EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"


# MAX_TOKENS = 512
# TEMPERATURE_GEN = 0.7
# TEMPERATURE_EVAL = 0.2

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
TOP_K = int(os.getenv("TOP_K", "5"))

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD"))

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX", "ragbot")
PINECONE_DIMENSION = int(os.getenv("PINECONE_DIMENSION", "768"))