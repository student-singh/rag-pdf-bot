# import streamlit as st
# import os
# import tempfile
# import json
# from pdf_rag_chatbot import PDFRAGChatbot  # Backend import
# from config import DB_PATH

# # Page config
# st.set_page_config(
#     page_title="PDF RAG Chatbot",
#     page_icon="📄",
#     layout="wide",
#     initial_sidebar_state="collapsed"
# )

# # Custom CSS for chat styling
# st.markdown("""
#     <style>
#     .user-bubble { background-color: #e1f5fe; padding: 1rem; border-radius: 10px; margin: 0.5rem 0; }
#     .bot-bubble { background-color: #f3e5f5; padding: 1rem; border-radius: 10px; margin: 0.5rem 0; }
#     </style>
# """, unsafe_allow_html=True)

# # Session state init
# if "chatbot" not in st.session_state:
#     st.session_state.chatbot = None
# if "messages" not in st.session_state:
#     st.session_state.messages = []
# if "debug_visible" not in st.session_state:
#     st.session_state.debug_visible = False

# # Sidebar: Controls
# with st.sidebar:
#     st.title("📄 Controls")
    
#     # PDF Upload & Ingest
#     uploaded_file = st.file_uploader("Upload PDF", type="pdf")
#     temp_path = None
#     if uploaded_file is not None:
#         # Save to temp
#         with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
#             tmp.write(uploaded_file.getvalue())
#             temp_path = tmp.name
        
#         if st.button("🚀 Ingest PDF", type="primary"):
#             try:
#                 with st.spinner("Processing PDF: Extracting text, chunking, embedding..."):
#                     if st.session_state.chatbot is None:
#                         st.session_state.chatbot = PDFRAGChatbot(db_path=DB_PATH)
#                     st.session_state.chatbot.ingest_knowledge(temp_path)
#                     st.success("✅ PDF ingested! Ready to chat.")
#                 os.unlink(temp_path)  # Cleanup
#             except Exception as e:
#                 st.error(f"❌ Ingestion failed: {str(e)}")
#                 if temp_path and os.path.exists(temp_path):
#                     os.unlink(temp_path)
    
#     # Reset
#     if st.button("🗑️ Reset History"):
#         if st.session_state.chatbot:
#             st.session_state.chatbot.reset_history()
#         st.session_state.messages = []
#         st.rerun()
    
#     # Debug Toggle
#     st.session_state.debug_visible = st.checkbox("🔍 Show Debug (Rewritten Query & Chunks)")

# # Main UI
# st.title("🤖 PDF RAG Chatbot with Memory")
# st.markdown("**Upload a PDF → Ingest → Ask questions!** The bot uses PDF context and remembers your chat history.")

# # Chat Display
# for msg in st.session_state.messages:
#     role = "user" if msg["role"] == "user" else "assistant"
#     with st.chat_message(role, avatar="👤" if role == "user" else "🤖"):
#         st.markdown(msg["content"], unsafe_allow_html=True)
#         if msg.get("debug") and st.session_state.debug_visible:
#             with st.expander("🔧 Debug"):
#                 col1, col2 = st.columns(2)
#                 with col1:
#                     st.text_area("Rewritten Query", msg["debug"].get("rewritten_query", ""), disabled=True, height=100)
#                 with col2:
#                     st.text_area("Retrieved Chunks", "\n\n---\n\n".join(msg["debug"].get("retrieved_chunks", [])), disabled=True, height=100)

# # Prompt if no PDF
# if st.session_state.chatbot is None:
#     st.warning("👆 Upload and ingest a PDF in the sidebar to start!")
#     # st.stop() # Removed st.stop() to allow the UI to display the warning without a blank chat

# # Chat Input
# if st.session_state.chatbot is not None:
#     if prompt := st.chat_input("Ask about the PDF (e.g., 'What is the main idea in section 2?')"):
#         # Add user msg
#         st.session_state.messages.append({"role": "user", "content": prompt})
#         with st.chat_message("user", avatar="👤"):
#             st.markdown(prompt)
        
#         # Bot response
#         with st.chat_message("assistant", avatar="🤖"):
#             with st.spinner("🤔 Retrieving & Generating..."):
#                 response, _, debug = st.session_state.chatbot.chat(prompt)
#                 st.markdown(response)
            
#             # Add to messages with debug
#             st.session_state.messages.append({
#                 "role": "assistant",
#                 "content": response,
#                 "debug": debug
#             })
        
#         st.rerun()

# # Footer
# st.markdown("---")
# st.caption("💡 *Tip: Try follow-up questions—the bot remembers context!* | Powered by **Gemini** + **ChromaDB**")


























# -------------------------------------------------------------->
import streamlit as st
import os
import tempfile
import uuid
import json
from pdf_rag_chatbot import PDFRAGChatbot  # Backend import
from utils import (  # New import for DB utilities
    init_db, load_chats_from_db, create_new_chat_in_db,
    add_message_to_db, update_chat_name_in_db, delete_chat_from_db
)
from config import DB_PATH, CHAT_DB_PATH

# Page config (Updated to expanded and includes new DB_PATH import)
st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"  # Expanded for chat list
)

# Custom CSS for chat styling (unchanged)
st.markdown("""
    <style>
    .user-bubble { background-color: #e1f5fe; padding: 1rem; border-radius: 10px; margin: 0.5rem 0; }
    .bot-bubble { background-color: #f3e5f5; padding: 1rem; border-radius: 10px; margin: 0.5rem 0; }
    </style>
""", unsafe_allow_html=True)

# 1. NEW: Init DB on startup
# This ensures the SQLite file and tables are ready before loading data.
init_db()

# 2. Session state: Multi-chat support (Initializing with DB data)
# Note the changes in session state keys and their usage.
if "all_chats" not in st.session_state:
    st.session_state["all_chats"] = load_chats_from_db()  # Load all chats from DB
if "selected_chat" not in st.session_state:
    # Set the latest chat as selected, or None if no chats exist
    if st.session_state["all_chats"]:
        latest_chat_id = next(iter(reversed(list(st.session_state["all_chats"].keys()))))
        st.session_state["selected_chat"] = latest_chat_id
    else:
        st.session_state["selected_chat"] = None
        
# The RAG backend instance is now global and static to manage VDB access
if "global_chatbot" not in st.session_state:
    st.session_state["global_chatbot"] = PDFRAGChatbot(db_path=DB_PATH)
    
if "pdf_ingested" not in st.session_state:
    # We can't easily check the VDB status here without an extra VDB check method,
    # so we initialize it to False and rely on the ingestion flag.
    st.session_state["pdf_ingested"] = False 
    
if "debug_visible" not in st.session_state:
    st.session_state["debug_visible"] = False


# Sidebar: PDF Controls + Chat Management
with st.sidebar:
    st.title("📄 Controls & Chats")
    
    # --- PDF Upload & Ingest (Global, shared across chats) ---
    st.subheader("PDF Knowledge Base")
    uploaded_file = st.file_uploader("Upload PDF", type="pdf", key="pdf_uploader")
    temp_path = None
    
    if uploaded_file is not None:
        filename = uploaded_file.name  # FIX: Capture filename for auto-chat naming
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            temp_path = tmp.name
        
        if st.button("🚀 Ingest PDF", type="primary"):
            try:
                with st.spinner("Processing PDF: Extracting text, chunking, embedding..."):
                    # Use the shared global_chatbot instance for ingestion
                    st.session_state["global_chatbot"].ingest_knowledge(temp_path)
                    st.session_state["pdf_ingested"] = True
                    
                    # FIX: Auto-create/select chat tied to PDF if no chat selected
                    if st.session_state["selected_chat"] is None:
                        new_chat_id = str(uuid.uuid4())
                        chat_name = f"Chat on {filename}"  # Auto-name after PDF
                        create_new_chat_in_db(new_chat_id, chat_name)
                        st.session_state["all_chats"][new_chat_id] = {"name": chat_name, "messages": []}
                        
                        # Optional: Add welcome bot message to new chat
                        welcome_msg = {"role": "assistant", "content": f"PDF '{filename}' ingested! Ask me anything about it."}
                        st.session_state["all_chats"][new_chat_id]["messages"].append(welcome_msg)
                        add_message_to_db(new_chat_id, welcome_msg)
                        
                        st.session_state["selected_chat"] = new_chat_id
                        st.success(f"✅ PDF '{filename}' ingested globally! Created & selected chat: {chat_name}")
                    else:
                        st.success("✅ PDF ingested globally! All chats can now use it.")
                if temp_path:
                    os.unlink(temp_path)
            except Exception as e:
                st.error(f"❌ Ingestion failed: {str(e)}")
                if temp_path and os.path.exists(temp_path):
                    os.unlink(temp_path)
    
    # --- NEW: Chat Management ---
    st.markdown("---")
    st.subheader("Conversations")
    
    # Create New Chat Button
    if st.button("➕ New Chat", key="new_chat_button", use_container_width=True):
        new_chat_id = str(uuid.uuid4())
        create_new_chat_in_db(new_chat_id, "New Chat")
        
        # Init empty messages in session state
        st.session_state["all_chats"][new_chat_id] = {"name": "New Chat", "messages": []}
        st.session_state["selected_chat"] = new_chat_id
        st.rerun()
    
    st.markdown("<hr style='margin: 10px 0;'>", unsafe_allow_html=True)
    
    # List existing chats (newest first for better visibility)
    chat_ids_to_display = list(st.session_state["all_chats"].keys())
    
    # Use a loop to display chat buttons with a subtle highlight
    for chat_id in reversed(chat_ids_to_display):
        chat_data = st.session_state["all_chats"][chat_id]
        name = chat_data["name"]
        
        # Use columns for chat name and delete button
        col_chat, col_del = st.columns([0.8, 0.2])
        
        with col_chat:
            is_selected = chat_id == st.session_state["selected_chat"]
            
            button_style = "color: #1E88E5; font-weight: bold;" if is_selected else ""
            
            # Button for selecting the chat
            if st.button(name, key=f"chat_select_{chat_id}", use_container_width=True):
                 st.session_state["selected_chat"] = chat_id
                 st.rerun()

        with col_del:
            # Delete Button
            if st.button("🗑️", key=f"chat_delete_{chat_id}"):
                # 1. Delete from DB
                delete_chat_from_db(chat_id)
                # 2. Delete from session state
                del st.session_state["all_chats"][chat_id]
                # 3. Update selected chat
                if st.session_state["selected_chat"] == chat_id:
                    if st.session_state["all_chats"]:
                        # Select the newest chat remaining
                        new_select = next(iter(reversed(list(st.session_state["all_chats"].keys()))))
                        st.session_state["selected_chat"] = new_select
                    else:
                        st.session_state["selected_chat"] = None
                st.rerun()


# --- Main UI Content ---
st.title("🤖 PDF RAG Multi-Chat with Persistence")
st.markdown("**Upload PDF → Auto-creates chat → Query with history!** All features integrated.")

# Prompt if no PDF ingested
if not st.session_state["pdf_ingested"]:
    st.warning("👆 Ingest a PDF in the sidebar first to enable RAG!")
    st.stop()

# If no chat selected
if st.session_state["selected_chat"] is None:
    st.info("👈 Create or select a chat from the sidebar to begin.")
    st.stop()

# --- Active Chat Display and Logic ---
chat_id = st.session_state["selected_chat"]
chat_data = st.session_state["all_chats"][chat_id]
messages = chat_data["messages"]

# Display current chat name (editable)
current_name = st.text_input(
    label="Chat Name", 
    value=chat_data["name"], 
    key=f"name_input_{chat_id}",
    max_chars=50,
    label_visibility="collapsed"
)

# Check if name changed and update DB
if current_name != chat_data["name"]:
    chat_data["name"] = current_name
    update_chat_name_in_db(chat_id, current_name)
    # Rerunning is necessary to update the sidebar button label
    st.session_state["all_chats"][chat_id] = chat_data 
    st.rerun()

# FIX: Move debug toggle BEFORE display loop (affects all messages)
st.session_state["debug_visible"] = st.checkbox("🔍 Show Debug (Rewritten Query & Chunks)", key="debug_toggle")

# 3. Restore backend history for the currently selected chat
# Create a temporary chatbot instance for RAG processing, sharing the VDB.
# This ensures each chat has isolated memory (history) but shares the knowledge base.
per_chat_bot = PDFRAGChatbot(db_path=DB_PATH) 
per_chat_bot.load_history_from_messages(messages) # Load history from the message list
per_chat_bot.vdb_manager = st.session_state["global_chatbot"].vdb_manager  # Share the VectorDB connection/collection

# 4. Display chat history
for msg in messages:
    role = msg["role"]
    with st.chat_message(role, avatar="👤" if role == "user" else "🤖"):
        st.markdown(msg["content"], unsafe_allow_html=True)
        if msg.get("debug") and st.session_state["debug_visible"]:
            with st.expander("🔧 Debug"):
                col1, col2 = st.columns(2)
                with col1:
                    st.text_area("Rewritten Query", msg["debug"].get("rewritten_query", ""), disabled=True, height=100)
                with col2:
                    st.text_area("Retrieved Chunks", "\n\n---\n\n".join(msg["debug"].get("retrieved_chunks", [])), disabled=True, height=100)

# 5. Chat Input and Persistence Logic
if prompt := st.chat_input("Ask about the PDF..."):
    
    # 5a. Rename chat on first user message (if still "New Chat")
    if chat_data["name"] == "New Chat":
        new_name = prompt[:50]  # Truncate for UI
        chat_data["name"] = new_name
        update_chat_name_in_db(chat_id, new_name)
    
    # 5b. Add user message
    user_msg = {"role": "user", "content": prompt}
    messages.append(user_msg)
    add_message_to_db(chat_id, user_msg)
    
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)
    
    # 5c. Bot response
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("🤔 Retrieving & Generating..."):
            # Use the per_chat_bot instance with the loaded history
            response, _, debug = per_chat_bot.chat(prompt)
            st.markdown(response)
        
        # 5d. Add assistant message with debug
        bot_msg = {"role": "assistant", "content": response, "debug": debug}
        messages.append(bot_msg)
        add_message_to_db(chat_id, bot_msg)
    
    # 5e. Update session state for current chat and trigger rerun
    st.session_state["all_chats"][chat_id] = chat_data
    st.rerun()

# Footer (unchanged)
st.markdown("---")
st.caption("💡 *Tip: Ingest PDF → Auto-chat created! Switch for multi-doc if needed.* | Powered by **Gemini** + **ChromaDB** + **SQLite**")