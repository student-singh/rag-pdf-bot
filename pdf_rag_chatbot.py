# import os
# from dotenv import load_dotenv
# load_dotenv()

# # --- IMPORTS FOR CORE LOGIC ---
# from config import (
#     GEMINI_API_KEY, LLM_MODEL, HF_EMBEDDING_MODEL, COLLECTION_NAME, DB_PATH,
#     MAX_HISTORY_FOR_REWRITE, MAX_HISTORY_FOR_GENERATION, TOP_K_RETRIEVAL,
#     CHUNK_SIZE, CHUNK_OVERLAP
# )
# # # The GenerativeModel class should be imported directly from the SDK
# # from google import genai

# from google import genai
# from typing import List, Tuple, Dict
# from sentence_transformers import SentenceTransformer
# import numpy as np
# import chromadb

# # OPTIMIZATION: Replacing pypdf with fitz (PyMuPDF) for better text extraction
# import fitz 

# # Initialize the installed Google GenAI client (google-genai package)
# # The older `google.generativeai` API isn't available in this environment,
# # so use the `google.genai.Client` which is provided by `google-genai`.
# genai_client = genai.Client(api_key=GEMINI_API_KEY)


# def _extract_generated_text(response) -> str:
#     """Resiliently extract text from various GenAI response shapes.
#     The SDK may return objects with attributes like `text`, `candidates`,
#     `output`, or plain dicts. Try multiple fallbacks.
#     """
#     try:
#         # attribute `text` (older/simple wrappers)
#         if hasattr(response, 'text'):
#             return response.text.strip()

#         # candidates list (common in many generation responses)
#         if hasattr(response, 'candidates'):
#             c = getattr(response, 'candidates')
#             if c:
#                 first = c[0]
#                 if hasattr(first, 'content'):
#                     return first.content.strip()
#                 if isinstance(first, dict) and 'content' in first:
#                     return str(first['content']).strip()

#         # sometimes `output` or `outputs` contains candidates
#         if hasattr(response, 'output'):
#             out = getattr(response, 'output')
#             if out:
#                 first = out[0]
#                 if hasattr(first, 'content'):
#                     return first.content.strip()
#                 if isinstance(first, dict) and 'content' in first:
#                     return str(first['content']).strip()

#         if isinstance(response, dict):
#             # try some common keys
#             for key in ('text', 'output', 'outputs', 'candidates'):
#                 if key in response:
#                     val = response[key]
#                     if isinstance(val, list) and val:
#                         first = val[0]
#                         if isinstance(first, dict) and 'content' in first:
#                             return str(first['content']).strip()
#                         if isinstance(first, str):
#                             return first.strip()
#                     if isinstance(val, str):
#                         return val.strip()
#     except Exception:
#         pass
#     # fallback to string representation
#     return str(response)

# # --- PDF Loader and Chunker (OPTIMIZED) ---
# def load_pdf(pdf_path: str) -> str:
#     """Load text from PDF using PyMuPDF (fitz) for better layout fidelity."""
#     if not os.path.exists(pdf_path):
#         raise FileNotFoundError(f"PDF not found: {pdf_path}")
    
#     text = ""
#     try:
#         doc = fitz.open(pdf_path) 
#         for page in doc:
#             # get_text("text") provides cleaner, more sequential text extraction
#             page_text = page.get_text("text") 
#             if page_text:
#                 # Use a paragraph break marker
#                 text += page_text + "\n\n" 
#         doc.close()
#     except Exception as e:
#         print(f"Error reading PDF with fitz: {e}")
#         return ""
        
#     return text.strip()

# def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
#     """Chunk text by breaking into paragraphs/blocks first, then by size/overlap."""
#     if not text:
#         return []
        
#     # 1. Split the text into meaningful blocks (paragraphs)
#     blocks = text.split('\n\n')
    
#     final_chunks = []
#     current_chunk = ""
    
#     for block in blocks:
#         block = block.strip()
#         if len(block) < 50: # Ignore very small blocks
#             continue
            
#         # Check if adding the block exceeds the size limit
#         if len(current_chunk) + len(block) + 2 < chunk_size:
#             current_chunk += block + "\n\n"
#         else:
#             # Finalize the current chunk
#             if current_chunk:
#                 final_chunks.append(current_chunk.strip())
            
#             # Start a new chunk, simple overlapping by taking the last paragraph
#             # The simple overlap logic here is a trade-off for not including a full
#             # RecursiveCharacterTextSplitter dependency.
#             if final_chunks and overlap > 0:
#                 last_paragraph = final_chunks[-1].split('\n\n')[-1]
#                 current_chunk = last_paragraph + "\n\n" + block + "\n\n"
#             else:
#                  current_chunk = block + "\n\n"
            
#     # Add the last chunk
#     if current_chunk:
#         final_chunks.append(current_chunk.strip())

#     return final_chunks

# # --- HuggingFace Embedder ---
# class HuggingFaceEmbedder:
#     """Handles embedding generation using Hugging Face sentence-transformers (local)."""
    
#     def __init__(self, model_name: str = HF_EMBEDDING_MODEL):
#         self.model = SentenceTransformer(model_name)
    
#     def embed(self, texts: str | List[str]) -> List[List[float]]:
#         """Generate embeddings for single or multiple texts."""
#         if isinstance(texts, str):
#             texts = [texts]
#         embeddings_raw = self.model.encode(texts)
#         return np.array(embeddings_raw).tolist()

# # --- VectorDBManager ---
# class VectorDBManager:
#     """Manages the Chroma vector database for storing and retrieving document chunks."""
    
#     def __init__(self, db_path: str = DB_PATH, collection_name: str = COLLECTION_NAME):
#         self.db_path = db_path
#         self.collection_name = collection_name
#         self.embedder = HuggingFaceEmbedder()
#         self.client = chromadb.PersistentClient(path=db_path)
#         self.collection = self._get_or_create_collection()
    
#     def _get_or_create_collection(self):
#         """Get existing collection or create a new one."""
#         try:
#             return self.client.get_collection(self.collection_name)
#         except:
#             # Use cosine similarity for HNSW index
#             return self.client.create_collection(
#                 name=self.collection_name,
#                 metadata={"hnsw:space": "cosine"},
#                 # Embedder function cannot be passed easily, so we rely on manually created embeddings
#             )
    
#     def ingest_pdf(self, pdf_path: str):
#         """Load PDF, chunk it, embed, and store in vector DB."""
#         full_text = load_pdf(pdf_path)
#         chunks = chunk_text(full_text)
#         if not chunks:
#             raise ValueError("No text extracted from PDF or chunks too small.")
        
#         ids = [f"chunk_{i}" for i in range(len(chunks))]
#         embeddings = self.embedder.embed(chunks)
        
#         self.collection.add(
#             ids=ids,
#             documents=chunks,
#             embeddings=embeddings
#         )
#         print(f"✅ Ingested {len(chunks)} chunks from {pdf_path}.")
    
#     def retrieve(self, query_embedding: List[float], top_k: int = TOP_K_RETRIEVAL) -> List[str]:
#         """Retrieve top-k relevant documents based on query embedding."""
#         results = self.collection.query(
#             query_embeddings=[query_embedding],
#             n_results=top_k
#         )
#         return results['documents'][0] if results['documents'] else []

# # --- QueryRewriter ---








# # class QueryRewriter:
# #     """Rewrites queries using conversation history for better context awareness."""
    
# #     def __init__(self, model_name: str = LLM_MODEL):
# #         self.model = genai.GenerativeModel(model_name) # Initialize the model object
# #         self.max_history = MAX_HISTORY_FOR_REWRITE






# class QueryRewriter:
#     """Rewrites queries using conversation history for better context awareness."""
    
#     def __init__(self, model_name: str = LLM_MODEL):
#         # Use the installed google-genai client
#         # self.model = genai.GenerativeModel(model_name) # Initialize the model object
#         self.model = genai.get_model(model_name)
#         self.client = genai_client
#         self.model_name = model_name
#         self.max_history = MAX_HISTORY_FOR_REWRITE
    
#     def rewrite(self, query: str, history: List[str]) -> str:
#         """Rewrite the query incorporating recent history."""
#         recent_history = history[-self.max_history:] if history else []
#         history_str = "\n".join(recent_history) if recent_history else "No previous conversation."
        
#         rewrite_prompt = f"""You are a helpful assistant that rewrites user queries for better retrieval from a PDF knowledge base.
# Make the query more specific, contextual, and detailed by incorporating relevant details from the conversation history.
# Focus on PDF concepts; keep it concise (1-2 sentences).

# Conversation history:
# {history_str}

# Original user query: {query}

# Rewritten query:"""
#         response = self.client.models.generate_content(model=self.model_name, contents=rewrite_prompt)
#         return _extract_generated_text(response)

# # --- ResponseGenerator ---






# class ResponseGenerator:
#     """Generates responses using LLM with context and history."""
    
#     def __init__(self, model_name: str = LLM_MODEL):
#         # **THIS IS THE MISSING or INCORRECT LINE**
#         self.client = genai_client
#         # self.model = genai.GenerativeModel(model_name) # Initialize the model object
#         self.model = genai.get_model(model_name)
#         self.max_history = MAX_HISTORY_FOR_GENERATION
#         self.model_name = model_name









# # class ResponseGenerator:
# #     """Generates responses using LLM with context and history."""
    
# #     def __init__(self, model_name: str = LLM_MODEL):
# #         # Use the installed google-genai client
# #         self.client = genai_client
# #         self.model_name = model_name
# #         self.max_history = MAX_HISTORY_FOR_GENERATION


    
#     def generate(self, query: str, history: List[str], context: List[str]) -> str:
#         """Generate a response based on query, history, and retrieved context."""
#         recent_history = history[-self.max_history:] if history else []
#         history_str = "\n".join(recent_history) if recent_history else "No previous conversation."
#         context_str = "\n---\n".join(context) if context else "No relevant PDF context found."
        
#         generation_prompt = f"""You are a knowledgeable assistant answering questions based solely on the provided PDF context.
# Be accurate, concise, and helpful. Reference the context implicitly. If the context doesn't cover the query, say "Based on the PDF, I don't have enough info—please clarify or ask about another section."

# Conversation history:
# {history_str}

# Relevant PDF context:
# {context_str}

# User query: {query}

# Your response (natural and engaging):"""
#         response = self.model.generate_content(generation_prompt)
#         return response.text.strip()

# # --- PDFRAGChatbot ---
# class PDFRAGChatbot:
#     """Main chatbot class integrating all components for PDF RAG with memory."""
    
#     def __init__(self, db_path: str = DB_PATH):
#         self.vdb_manager = VectorDBManager(db_path)
#         self.query_rewriter = QueryRewriter()
#         self.response_generator = ResponseGenerator()
#         self.history: List[str] = []
#         self.last_debug: Dict = {}  # For frontend debug
    
#     def ingest_knowledge(self, pdf_path: str):
#         """Ingest PDF: load, chunk, embed, store."""
#         self.vdb_manager.ingest_pdf(pdf_path)
    
#     def chat(self, query: str) -> Tuple[str, List[str], Dict]:
#         """Process a user query: rewrite, retrieve, generate, update history.
#         Returns: (response, history_copy, debug_info)"""
#         # Step 1: Rewrite query
#         rewritten_query = self.query_rewriter.rewrite(query, self.history)
        
#         # Step 2: Retrieve context
#         # Embed the rewritten query
#         query_embedding = self.vdb_manager.embedder.embed(rewritten_query)[0]
#         context = self.vdb_manager.retrieve(query_embedding)
        
#         # Step 3: Generate response
#         response = self.response_generator.generate(rewritten_query, self.history, context)
        
#         # Update history
#         self.history.append(f"User: {query}")
#         self.history.append(f"Bot: {response}")
        
#         # Debug info
#         self.last_debug = {
#             "rewritten_query": rewritten_query,
#             "retrieved_chunks": context,
#             "num_chunks": len(context)
#         }
        
#         return response, self.history.copy(), self.last_debug
    
#     def reset_history(self):
#         """Reset conversation history."""
#         self.history = []
#         self.last_debug = {}




# import os
# from dotenv import load_dotenv
# load_dotenv()

# # --- IMPORTS FOR CORE LOGIC ---
# from config import (
#     GEMINI_API_KEY, LLM_MODEL, HF_EMBEDDING_MODEL, COLLECTION_NAME, DB_PATH,
#     MAX_HISTORY_FOR_REWRITE, MAX_HISTORY_FOR_GENERATION, TOP_K_RETRIEVAL,
#     CHUNK_SIZE, CHUNK_OVERLAP
# )

# from google import genai
# from typing import List, Tuple, Dict
# from sentence_transformers import SentenceTransformer
# import numpy as np
# import chromadb

# # OPTIMIZATION: Replacing pypdf with fitz (PyMuPDF) for better text extraction
# import fitz 

# # 🛠️ FIX: Initialize the Google GenAI Client globally and use it in all RAG classes.
# # The 'google-genai' package exposes the Client class directly under 'genai'.
# # This is the most stable approach, resolving all 'AttributeError' issues.
# try:
#     genai_client = genai.Client(api_key=GEMINI_API_KEY)
# except AttributeError:
#     # Fallback/Older method if direct Client is not available (less likely with recent versions)
#     # If this happens, ensure your GEMINI_API_KEY is correctly loaded.
#     print("Warning: genai.Client not found. Ensure you have the latest 'google-genai' installed.")
#     # Attempting to use the older genai.configure method as a last resort
#     # You MUST comment out the genai_client = ... line if using genai.configure
#     # genai.configure(api_key=GEMINI_API_KEY)
#     raise

# # --- Utility Function for Robust Text Extraction ---
# def _extract_generated_text(response) -> str:
#     """Resiliently extract text from a Gemini API response object."""
#     try:
#         # Check for the primary 'text' attribute first
#         if hasattr(response, 'text') and response.text:
#             return response.text.strip()
            
#         # Check for the 'candidates' structure (standard API response)
#         if hasattr(response, 'candidates') and response.candidates:
#             # Check the first candidate for a 'text' or 'content' attribute
#             candidate = response.candidates[0]
#             if hasattr(candidate, 'text') and candidate.text:
#                 return candidate.text.strip()
#             # Handle the structure where text is deeply nested (e.g., candidate.content.parts[0].text)
#             if hasattr(candidate, 'content') and hasattr(candidate.content, 'parts') and candidate.content.parts:
#                 for part in candidate.content.parts:
#                     if hasattr(part, 'text') and part.text:
#                         return part.text.strip()
#     except Exception:
#         # If extraction fails, return the full string representation for debugging
#         return str(response)
    
#     return "" # Return empty string if no text could be extracted


# # --- PDF Loader and Chunker (OPTIMIZED) ---
# def load_pdf(pdf_path: str) -> str:
#     """Load text from PDF using PyMuPDF (fitz) for better layout fidelity."""
#     if not os.path.exists(pdf_path):
#         raise FileNotFoundError(f"PDF not found: {pdf_path}")
    
#     text = ""
#     try:
#         doc = fitz.open(pdf_path) 
#         for page in doc:
#             page_text = page.get_text("text") 
#             if page_text:
#                 text += page_text + "\n\n" 
#         doc.close()
#     except Exception as e:
#         print(f"Error reading PDF with fitz: {e}")
#         return ""
        
#     return text.strip()

# def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
#     """Chunk text by breaking into paragraphs/blocks first, then by size/overlap."""
#     if not text:
#         return []
        
#     blocks = text.split('\n\n')
#     final_chunks = []
#     current_chunk = ""
    
#     for block in blocks:
#         block = block.strip()
#         if len(block) < 50: 
#             continue
            
#         if len(current_chunk) + len(block) + 2 < chunk_size:
#             current_chunk += block + "\n\n"
#         else:
#             if current_chunk:
#                 final_chunks.append(current_chunk.strip())
            
#             if final_chunks and overlap > 0:
#                 # Simple overlap: carry over the last paragraph of the previous chunk
#                 last_paragraph = final_chunks[-1].split('\n\n')[-1]
#                 current_chunk = last_paragraph + "\n\n" + block + "\n\n"
#             else:
#                  current_chunk = block + "\n\n"
            
#     if current_chunk:
#         final_chunks.append(current_chunk.strip())

#     return final_chunks

# # --- HuggingFace Embedder ---
# class HuggingFaceEmbedder:
#     """Handles embedding generation using Hugging Face sentence-transformers (local)."""
    
#     def __init__(self, model_name: str = HF_EMBEDDING_MODEL):
#         self.model = SentenceTransformer(model_name)
    
#     def embed(self, texts: str | List[str]) -> List[List[float]]:
#         """Generate embeddings for single or multiple texts."""
#         if isinstance(texts, str):
#             texts = [texts]
#         embeddings_raw = self.model.encode(texts)
#         return np.array(embeddings_raw).tolist()

# # --- VectorDBManager ---
# class VectorDBManager:
#     """Manages the Chroma vector database for storing and retrieving document chunks."""
    
#     def __init__(self, db_path: str = DB_PATH, collection_name: str = COLLECTION_NAME):
#         self.db_path = db_path
#         self.collection_name = collection_name
#         self.embedder = HuggingFaceEmbedder()
#         self.client = chromadb.PersistentClient(path=db_path)
#         self.collection = self._get_or_create_collection()
    
#     def _get_or_create_collection(self):
#         """Get existing collection or create a new one."""
#         try:
#             return self.client.get_collection(self.collection_name)
#         except:
#             return self.client.create_collection(
#                 name=self.collection_name,
#                 metadata={"hnsw:space": "cosine"},
#             )
    
#     def ingest_pdf(self, pdf_path: str):
#         """Load PDF, chunk it, embed, and store in vector DB."""
#         full_text = load_pdf(pdf_path)
#         chunks = chunk_text(full_text)
#         if not chunks:
#             raise ValueError("No text extracted from PDF or chunks too small.")
        
#         ids = [f"chunk_{i}" for i in range(len(chunks))]
#         embeddings = self.embedder.embed(chunks)
        
#         self.collection.add(
#             ids=ids,
#             documents=chunks,
#             embeddings=embeddings
#         )
#         print(f"✅ Ingested {len(chunks)} chunks from {pdf_path}.")
    
#     def retrieve(self, query_embedding: List[float], top_k: int = TOP_K_RETRIEVAL) -> List[str]:
#         """Retrieve top-k relevant documents based on query embedding."""
#         results = self.collection.query(
#             query_embeddings=[query_embedding],
#             n_results=top_k
#         )
#         return results['documents'][0] if results['documents'] else []

# # --- QueryRewriter ---
# class QueryRewriter:
#     """Rewrites queries using conversation history for better context awareness."""
    
#     def __init__(self, model_name: str = LLM_MODEL):
#         self.client = genai_client # 🛠️ FIX: Use the global client instance
#         self.model_name = model_name
#         self.max_history = MAX_HISTORY_FOR_REWRITE
    
#     def rewrite(self, query: str, history: List[str]) -> str:
#         """Rewrite the query incorporating recent history."""
#         recent_history = history[-self.max_history:] if history else []
#         history_str = "\n".join(recent_history) if recent_history else "No previous conversation."
        
#         rewrite_prompt = f"""You are a helpful assistant that rewrites user queries for better retrieval from a PDF knowledge base.
# Make the query more specific, contextual, and detailed by incorporating relevant details from the conversation history.
# Focus on PDF concepts; keep it concise (1-2 sentences).

# Conversation history:
# {history_str}

# Original user query: {query}

# Rewritten query:"""
#         # 🛠️ FIX: Call generate_content directly on the client's models attribute
#         response = self.client.models.generate_content(
#             model=self.model_name, 
#             contents=rewrite_prompt
#         )
#         return _extract_generated_text(response)

# # --- ResponseGenerator ---
# class ResponseGenerator:
#     """Generates responses using LLM with context and history."""
    
#     def __init__(self, model_name: str = LLM_MODEL):
#         self.client = genai_client # 🛠️ FIX: Use the global client instance
#         self.model_name = model_name
#         self.max_history = MAX_HISTORY_FOR_GENERATION
    
#     def generate(self, query: str, history: List[str], context: List[str]) -> str:
#         """Generate a response based on query, history, and retrieved context."""
#         recent_history = history[-self.max_history:] if history else []
#         history_str = "\n".join(recent_history) if recent_history else "No previous conversation."
#         context_str = "\n---\n".join(context) if context else "No relevant PDF context found."
        
#         generation_prompt = f"""You are a knowledgeable assistant answering questions based solely on the provided PDF context.
# Be accurate, concise, and helpful. Reference the context implicitly. If the context doesn't cover the query, say "Based on the PDF, I don't have enough info—please clarify or ask about another section."

# Conversation history:
# {history_str}

# Relevant PDF context:
# {context_str}

# User query: {query}

# Your response (natural and engaging):"""
#         # 🛠️ FIX: Call generate_content directly on the client's models attribute
#         response = self.client.models.generate_content(
#             model=self.model_name, 
#             contents=generation_prompt
#         )
#         return _extract_generated_text(response)

# # --- PDFRAGChatbot ---
# class PDFRAGChatbot:
#     """Main chatbot class integrating all components for PDF RAG with memory."""
    
#     def __init__(self, db_path: str = DB_PATH):
#         self.vdb_manager = VectorDBManager(db_path)
#         self.query_rewriter = QueryRewriter()
#         self.response_generator = ResponseGenerator()
#         self.history: List[str] = []
#         self.last_debug: Dict = {}  # For frontend debug
    
#     def ingest_knowledge(self, pdf_path: str):
#         """Ingest PDF: load, chunk, embed, store."""
#         self.vdb_manager.ingest_pdf(pdf_path)
    
#     def chat(self, query: str) -> Tuple[str, List[str], Dict]:
#         """Process a user query: rewrite, retrieve, generate, update history.
#         Returns: (response, history_copy, debug_info)"""
#         # Step 1: Rewrite query
#         rewritten_query = self.query_rewriter.rewrite(query, self.history)
        
#         # Step 2: Retrieve context
#         # Embed the rewritten query
#         query_embedding = self.vdb_manager.embedder.embed(rewritten_query)[0]
#         context = self.vdb_manager.retrieve(query_embedding)
        
#         # Step 3: Generate response
#         response = self.response_generator.generate(rewritten_query, self.history, context)
        
#         # Update history
#         self.history.append(f"User: {query}")
#         self.history.append(f"Bot: {response}")
        
#         # Debug info
#         self.last_debug = {
#             "rewritten_query": rewritten_query,
#             "retrieved_chunks": context,
#             "num_chunks": len(context)
#         }
        
#         return response, self.history.copy(), self.last_debug
    
#     def reset_history(self):
#         """Reset conversation history."""
#         self.history = []
#         self.last_debug = {}














# Working correctly it is the code before modifiying to fix the redundant ingestion issue.




# import os
# from dotenv import load_dotenv
# load_dotenv()

# # --- IMPORTS FOR CORE LOGIC ---
# from config import (
#     GEMINI_API_KEY, LLM_MODEL, HF_EMBEDDING_MODEL, COLLECTION_NAME, DB_PATH,
#     MAX_HISTORY_FOR_REWRITE, MAX_HISTORY_FOR_GENERATION, TOP_K_RETRIEVAL,
#     CHUNK_SIZE, CHUNK_OVERLAP
# )

# from google import genai
# from typing import List, Tuple, Dict
# from sentence_transformers import SentenceTransformer
# import numpy as np
# import chromadb
# import re # Added for pattern matching/greetings

# # OPTIMIZATION: Replacing pypdf with fitz (PyMuPDF) for better text extraction
# import fitz 

# # 🛠️ FIX: Initialize the Google GenAI Client globally and use it in all RAG classes.
# # The 'google-genai' package exposes the Client class directly under 'genai'.
# # This is the most stable approach, resolving all 'AttributeError' issues.
# try:
#     genai_client = genai.Client(api_key=GEMINI_API_KEY)
# except AttributeError:
#     # Fallback/Older method if direct Client is not available (less likely with recent versions)
#     print("Warning: genai.Client not found. Ensure you have the latest 'google-genai' installed.")
#     raise

# # --- Utility Function for Robust Text Extraction ---
# def _extract_generated_text(response) -> str:
#     """Resiliently extract text from a Gemini API response object."""
#     try:
#         # Check for the primary 'text' attribute first
#         if hasattr(response, 'text') and response.text:
#             return response.text.strip()
            
#         # Check for the 'candidates' structure (standard API response)
#         if hasattr(response, 'candidates') and response.candidates:
#             # Check the first candidate for a 'text' or 'content' attribute
#             candidate = response.candidates[0]
#             if hasattr(candidate, 'text') and candidate.text:
#                 return candidate.text.strip()
#             # Handle the structure where text is deeply nested (e.g., candidate.content.parts[0].text)
#             if hasattr(candidate, 'content') and hasattr(candidate.content, 'parts') and candidate.content.parts:
#                 for part in candidate.content.parts:
#                     if hasattr(part, 'text') and part.text:
#                         return part.text.strip()
#     except Exception:
#         # If extraction fails, return the full string representation for debugging
#         return str(response)
    
#     return "" # Return empty string if no text could be extracted


# # --- PDF Loader and Chunker (OPTIMIZED) ---
# def load_pdf(pdf_path: str) -> str:
#     """Load text from PDF using PyMuPDF (fitz) for better layout fidelity."""
#     if not os.path.exists(pdf_path):
#         raise FileNotFoundError(f"PDF not found: {pdf_path}")
    
#     text = ""
#     try:
#         doc = fitz.open(pdf_path) 
#         for page in doc:
#             page_text = page.get_text("text") 
#             if page_text:
#                 text += page_text + "\n\n" 
#         doc.close()
#     except Exception as e:
#         print(f"Error reading PDF with fitz: {e}")
#         return ""
        
#     return text.strip()

# def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
#     """Chunk text by breaking into paragraphs/blocks first, then by size/overlap."""
#     if not text:
#         return []
        
#     blocks = text.split('\n\n')
#     final_chunks = []
#     current_chunk = ""
    
#     for block in blocks:
#         block = block.strip()
#         if len(block) < 50: 
#             continue
            
#         if len(current_chunk) + len(block) + 2 < chunk_size:
#             current_chunk += block + "\n\n"
#         else:
#             if current_chunk:
#                 final_chunks.append(current_chunk.strip())
            
#             if final_chunks and overlap > 0:
#                 # Simple overlap: carry over the last paragraph of the previous chunk
#                 last_paragraph = final_chunks[-1].split('\n\n')[-1]
#                 current_chunk = last_paragraph + "\n\n" + block + "\n\n"
#             else:
#                  current_chunk = block + "\n\n"
            
#     if current_chunk:
#         final_chunks.append(current_chunk.strip())

#     return final_chunks

# # --- HuggingFace Embedder ---
# class HuggingFaceEmbedder:
#     """Handles embedding generation using Hugging Face sentence-transformers (local)."""
    
#     def __init__(self, model_name: str = HF_EMBEDDING_MODEL):
#         self.model = SentenceTransformer(model_name)
    
#     def embed(self, texts: str | List[str]) -> List[List[float]]:
#         """Generate embeddings for single or multiple texts."""
#         if isinstance(texts, str):
#             texts = [texts]
#         embeddings_raw = self.model.encode(texts)
#         return np.array(embeddings_raw).tolist()

# # --- VectorDBManager ---
# class VectorDBManager:
#     """Manages the Chroma vector database for storing and retrieving document chunks."""
    
#     def __init__(self, db_path: str = DB_PATH, collection_name: str = COLLECTION_NAME):
#         self.db_path = db_path
#         self.collection_name = collection_name
#         self.embedder = HuggingFaceEmbedder()
#         self.client = chromadb.PersistentClient(path=db_path)
#         self.collection = self._get_or_create_collection()
    
#     def _get_or_create_collection(self):
#         """Get existing collection or create a new one."""
#         try:
#             return self.client.get_collection(self.collection_name)
#         except:
#             return self.client.create_collection(
#                 name=self.collection_name,
#                 metadata={"hnsw:space": "cosine"},
#             )
    
#     def ingest_pdf(self, pdf_path: str):
#         """Load PDF, chunk it, embed, and store in vector DB."""
#         full_text = load_pdf(pdf_path)
#         chunks = chunk_text(full_text)
#         if not chunks:
#             raise ValueError("No text extracted from PDF or chunks too small.")
        
#         ids = [f"chunk_{i}" for i in range(len(chunks))]
#         embeddings = self.embedder.embed(chunks)
        
#         self.collection.add(
#             ids=ids,
#             documents=chunks,
#             embeddings=embeddings
#         )
#         print(f"✅ Ingested {len(chunks)} chunks from {pdf_path}.")
    
#     def retrieve(self, query_embedding: List[float], top_k: int = TOP_K_RETRIEVAL) -> List[str]:
#         """Retrieve top-k relevant documents based on query embedding."""
#         results = self.collection.query(
#             query_embeddings=[query_embedding],
#             n_results=top_k
#         )
#         return results['documents'][0] if results['documents'] else []

# # --- QueryRewriter ---
# class QueryRewriter:
#     """Rewrites queries using conversation history for better context awareness."""
    
#     def __init__(self, model_name: str = LLM_MODEL):
#         self.client = genai_client 
#         self.model_name = model_name
#         self.max_history = MAX_HISTORY_FOR_REWRITE
        
#     def rewrite(self, query: str, history: List[str]) -> str:
#         """Rewrite the query incorporating recent history."""
#         recent_history = history[-self.max_history:] if history else []
#         history_str = "\n".join(recent_history) if recent_history else "No previous conversation."
        
#         # 💡 IMPROVEMENT 1: Smarter Rewriting Prompt
#         rewrite_prompt = f"""You are a helpful assistant that rewrites user queries for better retrieval from a PDF knowledge base.
# Your main goal is to make the query specific and self-contained for the retriever.

# **Crucial Rules for Rewriting:**
# 1. **ONLY** rewrite the query if it is vague, ambiguous, or directly refers to a previous topic (e.g., "tell me more," "what about that," "explain the second point").
# 2. **DO NOT** rewrite the query if it is already a direct, clear question about a new topic (e.g., "What is atomicity?"). In this case, just output the **Original user query** exactly as is.
# 3. If rewriting, incorporate relevant details from the **Conversation history** to make the query contextual and detailed.
# 4. Focus on PDF concepts and keep the final rewritten query concise (1-2 sentences).

# Conversation history:
# {history_str}

# Original user query: {query}

# Rewritten query:"""
        
#         response = self.client.models.generate_content(
#             model=self.model_name, 
#             contents=rewrite_prompt
#         )
#         return _extract_generated_text(response)

# # --- ResponseGenerator ---
# class ResponseGenerator:
#     """Generates responses using LLM with context and history."""
    
#     def __init__(self, model_name: str = LLM_MODEL):
#         self.client = genai_client 
#         self.model_name = model_name
#         self.max_history = MAX_HISTORY_FOR_GENERATION
    
#     def generate(self, query: str, history: List[str], context: List[str]) -> str:
#         """Generate a response based on query, history, and retrieved context."""
#         recent_history = history[-self.max_history:] if history else []
#         history_str = "\n".join(recent_history) if recent_history else "No previous conversation."
#         context_str = "\n---\n".join(context) if context else "No relevant PDF context found."
        
#         # 💡 IMPROVEMENT 2: Detailed and Authoritative Generation Prompt
#         generation_prompt = f"""You are a knowledgeable assistant answering questions **based strictly on the provided PDF context**.
# Your answers must be accurate, detailed (incorporating specific details like the Atomicity/Durability guarantees, as requested by the user's past feedback), concise, and helpful.

# **Instructions:**
# 1. **Answer ONLY using the provided PDF Context.** Do not use outside knowledge.
# 2. If the Context is empty, or the query cannot be answered, respond with the exact phrase: "Based on the PDF, I don't have enough info—please clarify or ask about another section."
# 3. Respond in a natural and engaging tone.

# Conversation history:
# {history_str}

# Relevant PDF context:
# {context_str}

# User query: {query}

# Your response:"""
        
#         response = self.client.models.generate_content(
#             model=self.model_name, 
#             contents=generation_prompt
#         )
#         return _extract_generated_text(response)

# # --- PDFRAGChatbot ---
# class PDFRAGChatbot:
#     """Main chatbot class integrating all components for PDF RAG with memory."""
    
#     def __init__(self, db_path: str = DB_PATH):
#         self.vdb_manager = VectorDBManager(db_path)
#         self.query_rewriter = QueryRewriter()
#         self.response_generator = ResponseGenerator()
#         self.history: List[str] = []
#         self.last_debug: Dict = {}  # For frontend debug

#         # Common greeting patterns to bypass RAG logic
#         self.greeting_patterns = re.compile(r'^(hi|hello|hey|how are you|whats up|good morning|good evening|who are you)\W*$', re.IGNORECASE)
#         # Standard greeting response
#         self.greeting_response = "Hello! I'm your RAG chatbot, ready to answer questions based on the PDF you uploaded. How can I help you today?"
    
#     def ingest_knowledge(self, pdf_path: str):
#         """Ingest PDF: load, chunk, embed, store."""
#         self.vdb_manager.ingest_pdf(pdf_path)
    
#     def chat(self, query: str) -> Tuple[str, List[str], Dict]:
#         """Process a user query: rewrite, retrieve, generate, update history.
#         Returns: (response, history_copy, debug_info)"""

#         # 💡 IMPROVEMENT 3: Handle Greetings and Trivial Queries First
#         if self.greeting_patterns.match(query.strip()):
#             response = self.greeting_response
#             self.history.append(f"User: {query}")
#             self.history.append(f"Bot: {response}")
#             self.last_debug = {"rewritten_query": "Greeting handled", "retrieved_chunks": [], "num_chunks": 0}
#             return response, self.history.copy(), self.last_debug

#         # Step 1: Rewrite query (smarter logic implemented in QueryRewriter prompt)
#         rewritten_query = self.query_rewriter.rewrite(query, self.history)
        
#         # Step 2: Retrieve context
#         # Embed the rewritten query
#         query_embedding = self.vdb_manager.embedder.embed(rewritten_query)[0]
#         context = self.vdb_manager.retrieve(query_embedding)
        
#         # Step 3: Generate response (detailed logic implemented in ResponseGenerator prompt)
#         response = self.response_generator.generate(rewritten_query, self.history, context)
        
#         # Update history
#         self.history.append(f"User: {query}")
#         self.history.append(f"Bot: {response}")
        
#         # Debug info
#         self.last_debug = {
#             "rewritten_query": rewritten_query,
#             "retrieved_chunks": context,
#             "num_chunks": len(context)
#         }
        
#         return response, self.history.copy(), self.last_debug
    
#     def reset_history(self):
#         """Reset conversation history."""
#         self.history = []
#         self.last_debug = {}








#   ----------------------------------------->>>>>>>>>>>>>>>>>>>>>>>>>>>>>>


# code for ✅ implementing PDF ingestion check to avoid redundant ingestion


# import os
# from dotenv import load_dotenv
# load_dotenv()

# # --- IMPORTS FOR CORE LOGIC ---
# from config import (
#     GEMINI_API_KEY, LLM_MODEL, HF_EMBEDDING_MODEL, COLLECTION_NAME, DB_PATH,
#     MAX_HISTORY_FOR_REWRITE, MAX_HISTORY_FOR_GENERATION, TOP_K_RETRIEVAL,
#     CHUNK_SIZE, CHUNK_OVERLAP
# )

# from google import genai
# from typing import List, Tuple, Dict
# from sentence_transformers import SentenceTransformer
# import numpy as np
# import chromadb
# import re 
# import hashlib # 💡 NEW: Added for generating unique file content hashes

# # OPTIMIZATION: Replacing pypdf with fitz (PyMuPDF) for better text extraction
# import fitz 

# # 🛠️ FIX: Initialize the Google GenAI Client globally and use it in all RAG classes.
# # The 'google-genai' package exposes the Client class directly under 'genai'.
# # This is the most stable approach, resolving all 'AttributeError' issues.
# try:
#     genai_client = genai.Client(api_key=GEMINI_API_KEY)
# except AttributeError:
#     # Fallback/Older method if direct Client is not available (less likely with recent versions)
#     print("Warning: genai.Client not found. Ensure you have the latest 'google-genai' installed.")
#     raise

# # --- Utility Function for Robust Text Extraction ---
# def _extract_generated_text(response) -> str:
#     """Resiliently extract text from a Gemini API response object."""
#     try:
#         # Check for the primary 'text' attribute first
#         if hasattr(response, 'text') and response.text:
#             return response.text.strip()
            
#         # Check for the 'candidates' structure (standard API response)
#         if hasattr(response, 'candidates') and response.candidates:
#             # Check the first candidate for a 'text' or 'content' attribute
#             candidate = response.candidates[0]
#             if hasattr(candidate, 'text') and candidate.text:
#                 return candidate.text.strip()
#             # Handle the structure where text is deeply nested (e.g., candidate.content.parts[0].text)
#             if hasattr(candidate, 'content') and hasattr(candidate.content, 'parts') and candidate.content.parts:
#                 for part in candidate.content.parts:
#                     if hasattr(part, 'text') and part.text:
#                         return part.text.strip()
#     except Exception:
#         # If extraction fails, return the full string representation for debugging
#         return str(response)
    
#     return "" # Return empty string if no text could be extracted


# # --- PDF Loader and Chunker (OPTIMIZED) ---
# def load_pdf(pdf_path: str) -> str:
#     """Load text from PDF using PyMuPDF (fitz) for better layout fidelity."""
#     if not os.path.exists(pdf_path):
#         raise FileNotFoundError(f"PDF not found: {pdf_path}")
    
#     text = ""
#     try:
#         doc = fitz.open(pdf_path) 
#         for page in doc:
#             page_text = page.get_text("text") 
#             if page_text:
#                 text += page_text + "\n\n" 
#         doc.close()
#     except Exception as e:
#         print(f"Error reading PDF with fitz: {e}")
#         return ""
        
#     return text.strip()

# def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
#     """Chunk text by breaking into paragraphs/blocks first, then by size/overlap."""
#     if not text:
#         return []
        
#     blocks = text.split('\n\n')
#     final_chunks = []
#     current_chunk = ""
    
#     for block in blocks:
#         block = block.strip()
#         if len(block) < 50: 
#             continue
            
#         if len(current_chunk) + len(block) + 2 < chunk_size:
#             current_chunk += block + "\n\n"
#         else:
#             if current_chunk:
#                 final_chunks.append(current_chunk.strip())
            
#             if final_chunks and overlap > 0:
#                 # Simple overlap: carry over the last paragraph of the previous chunk
#                 last_paragraph = final_chunks[-1].split('\n\n')[-1]
#                 current_chunk = last_paragraph + "\n\n" + block + "\n\n"
#             else:
#                  current_chunk = block + "\n\n"
            
#     if current_chunk:
#         final_chunks.append(current_chunk.strip())

#     return final_chunks

# # --- HuggingFace Embedder ---
# class HuggingFaceEmbedder:
#     """Handles embedding generation using Hugging Face sentence-transformers (local)."""
    
#     def __init__(self, model_name: str = HF_EMBEDDING_MODEL):
#         self.model = SentenceTransformer(model_name)
    
#     def embed(self, texts: str | List[str]) -> List[List[float]]:
#         """Generate embeddings for single or multiple texts."""
#         if isinstance(texts, str):
#             texts = [texts]
#         embeddings_raw = self.model.encode(texts)
#         return np.array(embeddings_raw).tolist()

# # --- VectorDBManager (MODIFIED FOR DUPLICATE CHECK) ---
# class VectorDBManager:
#     """Manages the Chroma vector database for storing and retrieving document chunks."""
    
#     def __init__(self, db_path: str = DB_PATH, collection_name: str = COLLECTION_NAME):
#         self.db_path = db_path
#         self.collection_name = collection_name
#         self.embedder = HuggingFaceEmbedder()
#         self.client = chromadb.PersistentClient(path=db_path)
#         self.collection = self._get_or_create_collection()
    
#     def _get_or_create_collection(self):
#         """Get existing collection or create a new one."""
#         try:
#             return self.client.get_collection(self.collection_name)
#         except:
#             return self.client.create_collection(
#                 name=self.collection_name,
#                 metadata={"hnsw:space": "cosine"},
#             )

#     def _get_file_hash(self, pdf_path: str) -> str:
#         """Generates a unique SHA256 hash based on the file content."""
#         hasher = hashlib.sha256()
#         try:
#             with open(pdf_path, 'rb') as file:
#                 # Read file in chunks to handle large files
#                 while True:
#                     chunk = file.read(4096) 
#                     if not chunk:
#                         break
#                     hasher.update(chunk)
#             return hasher.hexdigest()
#         except Exception:
#             # Fallback to file path hash if content hashing fails
#             return hashlib.sha256(pdf_path.encode()).hexdigest()
    
#     def ingest_pdf(self, pdf_path: str):
#         """Load PDF, chunk it, embed, and store in vector DB, checking for duplicates."""
        
#         # 1. Get a unique file fingerprint (content hash)
#         file_hash = self._get_file_hash(pdf_path)
#         doc_id_prefix = f"doc_{file_hash}_chunk_0"

#         # 2. Check for duplicate ingestion using the first chunk's ID
#         # If the ID for the first chunk exists, assume the entire document is ingested.
#         if self.collection.get(ids=[doc_id_prefix])['ids']:
#              print(f"⚠️ Document (Hash: {file_hash[:8]}) already ingested. Skipping embedding and addition.")
#              return 

#         # 3. Load and chunk the content
#         full_text = load_pdf(pdf_path)
#         chunks = chunk_text(full_text)
#         if not chunks:
#             raise ValueError("No text extracted from PDF or chunks too small.")
        
#         # 4. Create unique IDs using the file hash
#         ids = [f"doc_{file_hash}_chunk_{i}" for i in range(len(chunks))]
        
#         # 5. Embed and Add
#         print(f"⏳ Embedding {len(chunks)} chunks for {pdf_path}...")
#         embeddings = self.embedder.embed(chunks)
        
#         self.collection.add(
#             ids=ids,
#             documents=chunks,
#             embeddings=embeddings,
#             metadatas=[{"source": pdf_path, "doc_hash": file_hash} for _ in chunks]
#         )
#         print(f"✅ Ingested {len(chunks)} chunks from {pdf_path} (Hash: {file_hash[:8]}).")
    
#     def retrieve(self, query_embedding: List[float], top_k: int = TOP_K_RETRIEVAL) -> List[str]:
#         """Retrieve top-k relevant documents based on query embedding."""
#         results = self.collection.query(
#             query_embeddings=[query_embedding],
#             n_results=top_k
#         )
#         return results['documents'][0] if results['documents'] else []

# # --- QueryRewriter ---
# class QueryRewriter:
#     """Rewrites queries using conversation history for better context awareness."""
    
#     def __init__(self, model_name: str = LLM_MODEL):
#         self.client = genai_client 
#         self.model_name = model_name
#         self.max_history = MAX_HISTORY_FOR_REWRITE
        
#     def rewrite(self, query: str, history: List[str]) -> str:
#         """Rewrite the query incorporating recent history."""
#         recent_history = history[-self.max_history:] if history else []
#         history_str = "\n".join(recent_history) if recent_history else "No previous conversation."
        
#         # 💡 IMPROVEMENT: Smarter Rewriting Prompt
#         rewrite_prompt = f"""You are a helpful assistant that rewrites user queries for better retrieval from a PDF knowledge base.
# Your main goal is to make the query specific and self-contained for the retriever.

# **Crucial Rules for Rewriting:**
# 1. **ONLY** rewrite the query if it is vague, ambiguous, or directly refers to a previous topic (e.g., "tell me more," "what about that," "explain the second point").
# 2. **DO NOT** rewrite the query if it is already a direct, clear question about a new topic (e.g., "What is atomicity?"). In this case, just output the **Original user query** exactly as is.
# 3. If rewriting, incorporate relevant details from the **Conversation history** to make the query contextual and detailed.
# 4. Focus on PDF concepts and keep the final rewritten query concise (1-2 sentences).

# Conversation history:
# {history_str}

# Original user query: {query}

# Rewritten query:"""
        
#         response = self.client.models.generate_content(
#             model=self.model_name, 
#             contents=rewrite_prompt
#         )
#         return _extract_generated_text(response)

# # --- ResponseGenerator ---
# class ResponseGenerator:
#     """Generates responses using LLM with context and history."""
    
#     def __init__(self, model_name: str = LLM_MODEL):
#         self.client = genai_client 
#         self.model_name = model_name
#         self.max_history = MAX_HISTORY_FOR_GENERATION
    
#     def generate(self, query: str, history: List[str], context: List[str]) -> str:
#         """Generate a response based on query, history, and retrieved context."""
#         recent_history = history[-self.max_history:] if history else []
#         history_str = "\n".join(recent_history) if recent_history else "No previous conversation."
#         context_str = "\n---\n".join(context) if context else "No relevant PDF context found."
        
#         # 💡 IMPROVEMENT: Detailed and Authoritative Generation Prompt
#         generation_prompt = f"""You are a knowledgeable assistant answering questions **based strictly on the provided PDF context**.
# Your answers must be accurate, detailed (incorporating specific details like the Atomicity/Durability guarantees, as requested by the user's past feedback), concise, and helpful.

# **Instructions:**
# 1. **Answer ONLY using the provided PDF Context.** Do not use outside knowledge.
# 2. If the Context is empty, or the query cannot be answered, respond with the exact phrase: "Based on the PDF, I don't have enough info—please clarify or ask about another section."
# 3. Respond in a natural and engaging tone.

# Conversation history:
# {history_str}

# Relevant PDF context:
# {context_str}

# User query: {query}

# Your response:"""
        
#         response = self.client.models.generate_content(
#             model=self.model_name, 
#             contents=generation_prompt
#         )
#         return _extract_generated_text(response)

# # --- PDFRAGChatbot ---
# class PDFRAGChatbot:
#     """Main chatbot class integrating all components for PDF RAG with memory."""
    
#     def __init__(self, db_path: str = DB_PATH):
#         self.vdb_manager = VectorDBManager(db_path)
#         self.query_rewriter = QueryRewriter()
#         self.response_generator = ResponseGenerator()
#         self.history: List[str] = []
#         self.last_debug: Dict = {}  # For frontend debug

#         # Common greeting patterns to bypass RAG logic
#         self.greeting_patterns = re.compile(r'^(hi|hello|hey|how are you|whats up|good morning|good evening|who are you)\W*$', re.IGNORECASE)
#         # Standard greeting response
#         self.greeting_response = "Hello! I'm your RAG chatbot, ready to answer questions based on the PDF you uploaded. How can I help you today?"
    
#     def ingest_knowledge(self, pdf_path: str):
#         """Ingest PDF: load, chunk, embed, store."""
#         self.vdb_manager.ingest_pdf(pdf_path)
    
#     def chat(self, query: str) -> Tuple[str, List[str], Dict]:
#         """Process a user query: rewrite, retrieve, generate, update history.
#         Returns: (response, history_copy, debug_info)"""

#         # 💡 IMPROVEMENT: Handle Greetings and Trivial Queries First
#         if self.greeting_patterns.match(query.strip()):
#             response = self.greeting_response
#             self.history.append(f"User: {query}")
#             self.history.append(f"Bot: {response}")
#             self.last_debug = {"rewritten_query": "Greeting handled", "retrieved_chunks": [], "num_chunks": 0}
#             return response, self.history.copy(), self.last_debug

#         # Step 1: Rewrite query (smarter logic implemented in QueryRewriter prompt)
#         rewritten_query = self.query_rewriter.rewrite(query, self.history)
        
#         # Step 2: Retrieve context
#         # Embed the rewritten query
#         query_embedding = self.vdb_manager.embedder.embed(rewritten_query)[0]
#         context = self.vdb_manager.retrieve(query_embedding)
        
#         # Step 3: Generate response (detailed logic implemented in ResponseGenerator prompt)
#         response = self.response_generator.generate(rewritten_query, self.history, context)
        
#         # Update history
#         self.history.append(f"User: {query}")
#         self.history.append(f"Bot: {response}")
        
#         # Debug info
#         self.last_debug = {
#             "rewritten_query": rewritten_query,
#             "retrieved_chunks": context,
#             "num_chunks": len(context)
#         }
        
#         return response, self.history.copy(), self.last_debug
    
#     def reset_history(self):
#         """Reset conversation history."""
#         self.history = []
#         self.last_debug = {}

















# --------------------------------------->>>>>>>>>>>>>>>>>














import os
from dotenv import load_dotenv
load_dotenv()

# --- IMPORTS FOR CORE LOGIC ---
from config import (
    GEMINI_API_KEY, LLM_MODEL, HF_EMBEDDING_MODEL, COLLECTION_NAME, DB_PATH,
    MAX_HISTORY_FOR_REWRITE, MAX_HISTORY_FOR_GENERATION, TOP_K_RETRIEVAL,
    CHUNK_SIZE, CHUNK_OVERLAP
)

from google import genai
from typing import List, Tuple, Dict
from sentence_transformers import SentenceTransformer
import numpy as np
import chromadb
import re 
import hashlib # 💡 NEW: Added for generating unique file content hashes

# OPTIMIZATION: Replacing pypdf with fitz (PyMuPDF) for better text extraction
import fitz 

# 🛠️ FIX: Initialize the Google GenAI Client globally and use it in all RAG classes.
# The 'google-genai' package exposes the Client class directly under 'genai'.
try:
    genai_client = genai.Client(api_key=GEMINI_API_KEY)
except AttributeError:
    # Fallback/Older method if direct Client is not available (less likely with recent versions)
    print("Warning: genai.Client not found. Ensure you have the latest 'google-genai' installed.")
    raise

# --- Utility Function for Robust Text Extraction ---
def _extract_generated_text(response) -> str:
    """Resiliently extract text from a Gemini API response object."""
    try:
        # Check for the primary 'text' attribute first
        if hasattr(response, 'text') and response.text:
            return response.text.strip()
            
        # Check for the 'candidates' structure (standard API response)
        if hasattr(response, 'candidates') and response.candidates:
            # Check the first candidate for a 'text' or 'content' attribute
            candidate = response.candidates[0]
            if hasattr(candidate, 'text') and candidate.text:
                return candidate.text.strip()
            # Handle the structure where text is deeply nested (e.g., candidate.content.parts[0].text)
            if hasattr(candidate, 'content') and hasattr(candidate.content, 'parts') and candidate.content.parts:
                for part in candidate.content.parts:
                    if hasattr(part, 'text') and part.text:
                        return part.text.strip()
    except Exception:
        # If extraction fails, return the full string representation for debugging
        return str(response)
    
    return "" # Return empty string if no text could be extracted


# --- PDF Loader and Chunker (OPTIMIZED) ---
def load_pdf(pdf_path: str) -> str:
    """Load text from PDF using PyMuPDF (fitz) for better layout fidelity."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    
    text = ""
    try:
        doc = fitz.open(pdf_path) 
        for page in doc:
            page_text = page.get_text("text") 
            if page_text:
                text += page_text + "\n\n" 
        doc.close()
    except Exception as e:
        print(f"Error reading PDF with fitz: {e}")
        return ""
        
    return text.strip()

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Chunk text by breaking into paragraphs/blocks first, then by size/overlap."""
    if not text:
        return []
        
    blocks = text.split('\n\n')
    final_chunks = []
    current_chunk = ""
    
    for block in blocks:
        block = block.strip()
        if len(block) < 50: 
            continue
            
        if len(current_chunk) + len(block) + 2 < chunk_size:
            current_chunk += block + "\n\n"
        else:
            if current_chunk:
                final_chunks.append(current_chunk.strip())
            
            if final_chunks and overlap > 0:
                # Simple overlap: carry over the last paragraph of the previous chunk
                last_paragraph = final_chunks[-1].split('\n\n')[-1]
                current_chunk = last_paragraph + "\n\n" + block + "\n\n"
            else:
                 current_chunk = block + "\n\n"
            
    if current_chunk:
        final_chunks.append(current_chunk.strip())

    return final_chunks

# --- HuggingFace Embedder ---
class HuggingFaceEmbedder:
    """Handles embedding generation using Hugging Face sentence-transformers (local)."""
    
    def __init__(self, model_name: str = HF_EMBEDDING_MODEL):
        # Force loading the sentence-transformers model on CPU to avoid
        # moving meta-initialized tensors to a real device which raises
        # "Cannot copy out of meta tensor" errors. If you have a CUDA GPU
        # and a proper device-map/loading workflow, you can set device='cuda'.
        self.model = SentenceTransformer(model_name, device='cpu')
    
    def embed(self, texts: str | List[str]) -> List[List[float]]:
        """Generate embeddings for single or multiple texts."""
        if isinstance(texts, str):
            texts = [texts]
        embeddings_raw = self.model.encode(texts)
        return np.array(embeddings_raw).tolist()

# --- VectorDBManager (MODIFIED FOR DUPLICATE CHECK) ---
class VectorDBManager:
    """Manages the Chroma vector database for storing and retrieving document chunks."""
    
    def __init__(self, db_path: str = DB_PATH, collection_name: str = COLLECTION_NAME):
        self.db_path = db_path
        self.collection_name = collection_name
        self.embedder = HuggingFaceEmbedder()
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self._get_or_create_collection()
    
    def _get_or_create_collection(self):
        """Get existing collection or create a new one."""
        try:
            return self.client.get_collection(self.collection_name)
        except:
            return self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

    def _get_file_hash(self, pdf_path: str) -> str:
        """Generates a unique SHA256 hash based on the file content."""
        hasher = hashlib.sha256()
        try:
            with open(pdf_path, 'rb') as file:
                # Read file in chunks to handle large files
                while True:
                    chunk = file.read(4096) 
                    if not chunk:
                        break
                    hasher.update(chunk)
            return hasher.hexdigest()
        except Exception:
            # Fallback to file path hash if content hashing fails
            return hashlib.sha256(pdf_path.encode()).hexdigest()
    
    def ingest_pdf(self, pdf_path: str):
        """Load PDF, chunk it, embed, and store in vector DB, checking for duplicates."""
        
        # 1. Get a unique file fingerprint (content hash)
        file_hash = self._get_file_hash(pdf_path)
        doc_id_prefix = f"doc_{file_hash}_chunk_0"

        # 2. Check for duplicate ingestion using the first chunk's ID
        if self.collection.get(ids=[doc_id_prefix])['ids']:
             print(f"⚠️ Document (Hash: {file_hash[:8]}) already ingested. Skipping embedding and addition.")
             return 

        # 3. Load and chunk the content
        full_text = load_pdf(pdf_path)
        chunks = chunk_text(full_text)
        if not chunks:
            raise ValueError("No text extracted from PDF or chunks too small.")
        
        # 4. Create unique IDs using the file hash
        ids = [f"doc_{file_hash}_chunk_{i}" for i in range(len(chunks))]
        
        # 5. Embed and Add
        print(f"⏳ Embedding {len(chunks)} chunks for {pdf_path}...")
        embeddings = self.embedder.embed(chunks)
        
        self.collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=[{"source": pdf_path, "doc_hash": file_hash} for _ in chunks]
        )
        print(f"✅ Ingested {len(chunks)} chunks from {pdf_path} (Hash: {file_hash[:8]}).")
    
    def retrieve(self, query_embedding: List[float], top_k: int = TOP_K_RETRIEVAL) -> List[str]:
        """Retrieve top-k relevant documents based on query embedding."""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        return results['documents'][0] if results['documents'] else []

# --- QueryRewriter ---
class QueryRewriter:
    """Rewrites queries using conversation history for better context awareness."""
    
    def __init__(self, model_name: str = LLM_MODEL):
        self.client = genai_client 
        self.model_name = model_name
        self.max_history = MAX_HISTORY_FOR_REWRITE
        
    def rewrite(self, query: str, history: List[str]) -> str:
        """Rewrite the query incorporating recent history."""
        recent_history = history[-self.max_history:] if history else []
        history_str = "\n".join(recent_history) if recent_history else "No previous conversation."
        
        # 💡 IMPROVEMENT: Smarter Rewriting Prompt
        rewrite_prompt = f"""You are a helpful assistant that rewrites user queries for better retrieval from a PDF knowledge base.
Your main goal is to make the query specific and self-contained for the retriever.

**Crucial Rules for Rewriting:**
1. **ONLY** rewrite the query if it is vague, ambiguous, or directly refers to a previous topic (e.g., "tell me more," "what about that," "explain the second point").
2. **DO NOT** rewrite the query if it is already a direct, clear question about a new topic (e.g., "What is atomicity?"). In this case, just output the **Original user query** exactly as is.
3. If rewriting, incorporate relevant details from the **Conversation history** to make the query contextual and detailed.
4. Focus on PDF concepts and keep the final rewritten query concise (1-2 sentences).

Conversation history:
{history_str}

Original user query: {query}

Rewritten query:"""
        
        response = self.client.models.generate_content(
            model=self.model_name, 
            contents=rewrite_prompt
        )
        return _extract_generated_text(response)

# --- ResponseGenerator ---
class ResponseGenerator:
    """Generates responses using LLM with context and history."""
    
    def __init__(self, model_name: str = LLM_MODEL):
        self.client = genai_client 
        self.model_name = model_name
        self.max_history = MAX_HISTORY_FOR_GENERATION
    
    def generate(self, query: str, history: List[str], context: List[str]) -> str:
        """Generate a response based on query, history, and retrieved context."""
        recent_history = history[-self.max_history:] if history else []
        history_str = "\n".join(recent_history) if recent_history else "No previous conversation."
        context_str = "\n---\n".join(context) if context else "No relevant PDF context found."
        
        # 💡 IMPROVEMENT: Detailed and Authoritative Generation Prompt
        generation_prompt = f"""You are a knowledgeable assistant answering questions **based strictly on the provided PDF context**.
Your answers must be accurate, detailed, concise, and helpful.

**Instructions:**
1. **Answer ONLY using the provided PDF Context.** Do not use outside knowledge.
2. If the Context is empty, or the query cannot be answered, respond with the exact phrase: "Based on the PDF, I don't have enough info—please clarify or ask about another section."
3. Respond in a natural and engaging tone.

Conversation history:
{history_str}

Relevant PDF context:
{context_str}

User query: {query}

Your response:"""
        
        response = self.client.models.generate_content(
            model=self.model_name, 
            contents=generation_prompt
        )
        return _extract_generated_text(response)

# --- PDFRAGChatbot (UPDATED for DB Sync and Greeting) ---
class PDFRAGChatbot:
    """Main chatbot class integrating all components for PDF RAG with memory."""
    
    def __init__(self, db_path: str = DB_PATH):
        self.vdb_manager = VectorDBManager(db_path)
        self.query_rewriter = QueryRewriter()
        self.response_generator = ResponseGenerator()
        self.history: List[str] = [] # Internal: "User: query\nBot: response"
        self.last_debug = {}  # FIX: Uncommented for debug support

        # Common greeting patterns to bypass RAG logic
        self.greeting_patterns = re.compile(r'^(hi|hello|hey|how are you|whats up|good morning|good evening|who are you)\W*$', re.IGNORECASE)
        # Standard greeting response
        self.greeting_response = "Hello! I'm your RAG chatbot, ready to answer questions based on the PDF you uploaded. How can I help you today?"
    
    # NEW: Load history from DB messages list (for per-chat restore) - FIXED: No filter needed
    def load_history_from_messages(self, messages: List[Dict]) -> None:
        """Load history from DB messages: [{'role': 'user', 'content': str, 'debug': {}}, ...]. Ignores debug."""
        self.history = []
        for msg in messages:
            if msg['role'] == 'user':
                self.history.append(f"User: {msg['content']}")
            elif msg['role'] == 'assistant':  # Ignore debug in loading
                self.history.append(f"Bot: {msg['content']}")

    # NEW: Export history to DB-friendly list (for saving)
    def get_history_as_messages(self) -> List[Dict]:
        """Export self.history to [{'role': str, 'content': str}]."""
        messages = []
        for entry in self.history:
            if entry.startswith("User:"):
                content = entry[5:].strip()  # Remove "User: "
                messages.append({"role": "user", "content": content})
            elif entry.startswith("Bot:"):
                content = entry[4:].strip()  # Remove "Bot: "
                messages.append({"role": "assistant", "content": content})
        return messages

    def ingest_knowledge(self, pdf_path: str):
        """Ingest PDF: load, chunk, embed, store."""
        self.vdb_manager.ingest_pdf(pdf_path)
    
    def chat(self, query: str) -> Tuple[str, List[str], Dict]:
        """Process a user query: rewrite, retrieve, generate, update history.
        Returns: (response, history_copy, debug_info)"""

        # 💡 IMPROVEMENT: Handle Greetings and Trivial Queries First
        if self.greeting_patterns.match(query.strip()):
            response = self.greeting_response
            self.history.append(f"User: {query}")
            self.history.append(f"Bot: {response}")
            self.last_debug = {"rewritten_query": "Greeting handled", "retrieved_chunks": [], "num_chunks": 0}
            return response, self.history.copy(), self.last_debug

        # Step 1: Rewrite query (smarter logic implemented in QueryRewriter prompt)
        rewritten_query = self.query_rewriter.rewrite(query, self.history)
        
        # Step 2: Retrieve context
        # Embed the rewritten query
        query_embedding = self.vdb_manager.embedder.embed(rewritten_query)[0]
        context = self.vdb_manager.retrieve(query_embedding)
        
        # Step 3: Generate response (detailed logic implemented in ResponseGenerator prompt)
        response = self.response_generator.generate(rewritten_query, self.history, context)
        
        # Update history
        self.history.append(f"User: {query}")
        self.history.append(f"Bot: {response}")
        
        # Debug info
        self.last_debug = {
            "rewritten_query": rewritten_query,
            "retrieved_chunks": context,
            "num_chunks": len(context)
        }
        
        return response, self.history.copy(), self.last_debug
    
    def reset_history(self):
        """Reset conversation history."""
        self.history = []
        self.last_debug = {}