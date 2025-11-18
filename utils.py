import sqlite3
import uuid
import json
from datetime import datetime
from typing import Dict, List
from config import CHAT_DB_PATH
from pydantic import BaseModel  # Optional; for type hints (install if missing: pip install pydantic)

class ChatMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str
    debug: dict = {}  # Optional debug info

def init_db():
    """Initialize SQLite DB and create tables."""
    with sqlite3.connect(CHAT_DB_PATH) as conn:
        c = conn.cursor()
        # Chats table: id (PK), name, created_at
        c.execute("""
            CREATE TABLE IF NOT EXISTS chats (
                chat_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # Messages table: id (PK), chat_id (FK), role, content, debug_json, timestamp
        c.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                message_id TEXT PRIMARY KEY,
                chat_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                debug_json TEXT DEFAULT '{}',
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (chat_id) REFERENCES chats (chat_id)
            )
        """)
        conn.commit()
    print(f"✅ DB initialized: {CHAT_DB_PATH}")

def load_chats_from_db() -> Dict[str, Dict]:
    """Load all chats and messages into dict: {chat_id: {'name': str, 'messages': [ChatMessage,...]}}."""
    init_db()  # Ensure tables exist
    with sqlite3.connect(CHAT_DB_PATH) as conn:
        c = conn.cursor()
        c.execute("SELECT chat_id, name FROM chats ORDER BY created_at DESC")  # Newest first
        rows = c.fetchall()
        all_chats = {}
        for chat_id, name in rows:
            c.execute(
                "SELECT role, content, debug_json, timestamp FROM messages WHERE chat_id=? ORDER BY timestamp ASC",
                (chat_id,)
            )
            message_rows = c.fetchall()
            messages = []
            for role, content, debug_json, _ in message_rows:
                debug = json.loads(debug_json) if debug_json else {}
                messages.append(ChatMessage(role=role, content=content, debug=debug).dict())
            all_chats[chat_id] = {"name": name, "messages": messages}
        return all_chats

def create_new_chat_in_db(chat_id: str, name: str = "New Chat") -> None:
    """Create new chat and insert optional first message."""
    with sqlite3.connect(CHAT_DB_PATH) as conn:
        c = conn.cursor()
        c.execute("INSERT INTO chats (chat_id, name) VALUES (?, ?)", (chat_id, name))
        conn.commit()

def add_message_to_db(chat_id: str, message: Dict) -> None:
    """Add message to DB: {'role': str, 'content': str, 'debug': dict}."""
    debug_json = json.dumps(message.get('debug', {}))
    with sqlite3.connect(CHAT_DB_PATH) as conn:
        c = conn.cursor()
        message_id = str(uuid.uuid4())
        c.execute(
            "INSERT INTO messages (message_id, chat_id, role, content, debug_json) VALUES (?, ?, ?, ?, ?)",
            (message_id, chat_id, message['role'], message['content'], debug_json)
        )
        conn.commit()

def update_chat_name_in_db(chat_id: str, new_name: str) -> None:
    """Update chat name in DB."""
    with sqlite3.connect(CHAT_DB_PATH) as conn:
        c = conn.cursor()
        c.execute("UPDATE chats SET name = ? WHERE chat_id = ?", (new_name, chat_id))
        conn.commit()

# def delete_chat_from_db(chat_id: str) -> None:  # Optional: Add delete later
#     """Delete chat and its messages (bonus feature)."""
#     with sqlite3.connect(CHAT_DB_PATH) as conn:
#         c = conn.cursor()
#         c.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
#         c.execute("DELETE FROM chats WHERE chat_id = ?", (chat_id,))
#         conn.commit()





def delete_chat_from_db(chat_id: str) -> None:
    """Delete chat and messages."""
    with sqlite3.connect(CHAT_DB_PATH) as conn:
        c = conn.cursor()
        c.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
        c.execute("DELETE FROM chats WHERE chat_id = ?", (chat_id,))
        conn.commit()