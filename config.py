# import os
# from dotenv import load_dotenv

# load_dotenv()

# # API and Models
# GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
# LLM_MODEL = "gemini-2.5-flash-lite"  # Fast; use "gemini-1.5-pro" for better quality (slower)

# # Embeddings
# HF_EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Lightweight, accurate for English

# # Vector DB
# COLLECTION_NAME = "pdf_chunks"
# DB_PATH = "./chroma_db"  # Local persistent folder; created automatically

# # Chat Settings
# MAX_HISTORY_FOR_REWRITE = 6  # Max user/bot pairs for query rewriting
# MAX_HISTORY_FOR_GENERATION = 10  # Max for response generation
# TOP_K_RETRIEVAL = 3  # Top relevant chunks to fetch

# # Chunking
# CHUNK_SIZE = 500  # Approx. chars per chunk (adjust for doc density)
# CHUNK_OVERLAP = 50  # Char overlap to preserve context across chunks
















import os
from dotenv import load_dotenv
load_dotenv()

# API and Models
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
LLM_MODEL = "gemini-2.5-flash-lite"  # Fast; use "gemini-1.5-pro" for better quality (slower)

# Embeddings
HF_EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Lightweight, accurate for English

# Vector DB
COLLECTION_NAME = "pdf_chunks"
DB_PATH = "./chroma_db"  # Local persistent folder; created automatically

# Chat Persistence DB (NEW)
CHAT_DB_PATH = "./chat.db"  # SQLite file for multi-chat history

# Chat Settings
MAX_HISTORY_FOR_REWRITE = 6  # Max user/bot pairs for query rewriting
MAX_HISTORY_FOR_GENERATION = 10  # Max for response generation
TOP_K_RETRIEVAL = 3  # Top relevant chunks to fetch

# Chunking
CHUNK_SIZE = 500  # Approx. chars per chunk (adjust for doc density)
CHUNK_OVERLAP = 50  # Char overlap to preserve context across chunks