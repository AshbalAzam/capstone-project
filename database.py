import os
import sqlite3
import uuid
from pathlib import Path

# Set up the database path relative to this file
DB_PATH = Path(__file__).resolve().parent / "support.db"


def get_connection():
    """
    Establishes a connection to the SQLite database.
    Configures row_factory to sqlite3.Row for dictionary-like access.
    Enforces SQLite foreign key constraints.
    """
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db():
    """
    Initializes the database tables if they do not exist.
    """
    with get_connection() as conn:
        # 1. Sessions table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # 2. Messages table (conversations history)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                role TEXT,
                content TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            )
        """)
        
        # 3. Incidents table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS incidents (
                incident_id TEXT PRIMARY KEY,
                session_id TEXT,
                status TEXT,
                summary TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            )
        """)
        
        # 4. Investigation notes table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS investigation_notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                incident_id TEXT,
                action TEXT,
                evidence TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (incident_id) REFERENCES incidents(incident_id) ON DELETE CASCADE
            )
        """)
        
        conn.commit()


def ensure_session(session_id):
    """
    Ensures that a session entry exists in the sessions table.
    """
    with get_connection() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO sessions (session_id) VALUES (?)",
            (session_id,)
        )
        conn.commit()


def save_message(session_id, role, content):
    """
    Saves a chat message (user, assistant, or system) associated with a session.
    """
    ensure_session(session_id)
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)",
            (session_id, role, content)
        )
        conn.commit()


def get_messages(session_id, limit=12):
    """
    Retrieves the last N messages for a session, returned in chronological order.
    """
    with get_connection() as conn:
        # Retrieve the most recent messages first, limited by the limit parameter
        cursor = conn.execute(
            """
            SELECT role, content, created_at 
            FROM messages 
            WHERE session_id = ? 
            ORDER BY id DESC 
            LIMIT ?
            """,
            (session_id, limit)
        )
        rows = cursor.fetchall()
        
        # Reverse them to get chronological order (oldest to newest)
        messages = [
            {
                "role": row["role"],
                "content": row["content"],
                "created_at": row["created_at"]
            }
            for row in reversed(rows)
        ]
        return messages


def generate_incident_id():
    """
    Generates a unique incident ID in the format INC-XXXXXXXX (e.g., INC-A12B34CD).
    """
    unique_suffix = uuid.uuid4().hex[:8].upper()
    return f"INC-{unique_suffix}"


def create_incident(session_id, summary):
    """
    Creates an incident entry for a session.
    Returns the generated incident_id.
    """
    ensure_session(session_id)
    incident_id = generate_incident_id()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO incidents (incident_id, session_id, status, summary)
            VALUES (?, ?, 'open', ?)
            """,
            (incident_id, session_id, summary)
        )
        conn.commit()
    return incident_id


def incident_belongs_to_session(incident_id, session_id):
    """
    Checks if a given incident belongs to a specific session.
    """
    with get_connection() as conn:
        cursor = conn.execute(
            "SELECT 1 FROM incidents WHERE incident_id = ? AND session_id = ?",
            (incident_id, session_id)
        )
        return cursor.fetchone() is not None


def update_incident(incident_id, status, summary=None):
    """
    Updates the status and optional summary of an incident.
    Updates the updated_at timestamp.
    """
    with get_connection() as conn:
        if summary is not None:
            conn.execute(
                """
                UPDATE incidents 
                SET status = ?, summary = ?, updated_at = CURRENT_TIMESTAMP
                WHERE incident_id = ?
                """,
                (status, summary, incident_id)
            )
        else:
            conn.execute(
                """
                UPDATE incidents 
                SET status = ?, updated_at = CURRENT_TIMESTAMP
                WHERE incident_id = ?
                """,
                (status, incident_id)
            )
        conn.commit()


def add_investigation_note(incident_id, action, evidence):
    """
    Adds a detailed troubleshooting log/note to an incident.
    """
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO investigation_notes (incident_id, action, evidence)
            VALUES (?, ?, ?)
            """,
            (incident_id, action, evidence)
        )
        conn.commit()


def get_incident(incident_id):
    """
    Retrieves complete details of an incident including all investigation notes.
    Returns None if the incident is not found.
    """
    with get_connection() as conn:
        # Retrieve the incident details
        cursor = conn.execute(
            "SELECT * FROM incidents WHERE incident_id = ?",
            (incident_id,)
        )
        row = cursor.fetchone()
        if not row:
            return None
            
        incident = dict(row)
        
        # Retrieve the corresponding investigation notes
        notes_cursor = conn.execute(
            "SELECT * FROM investigation_notes WHERE incident_id = ? ORDER BY id ASC",
            (incident_id,)
        )
        notes = [dict(note_row) for note_row in notes_cursor.fetchall()]
        incident["notes"] = notes
        
        return incident


if __name__ == "__main__":
    print("--- Starting Module 2 Standalone Test (database.py) ---")
    
    # 1. Initialize Database
    print("Initializing SQLite Database...")
    init_db()
    
    # Clean up previous test runs if any
    if os.path.exists(DB_PATH):
        # We can clean up by deleting rows to have a clean test output
        with get_connection() as conn:
            conn.execute("DELETE FROM messages")
            conn.execute("DELETE FROM investigation_notes")
            conn.execute("DELETE FROM incidents")
            conn.execute("DELETE FROM sessions")
            conn.commit()
            print("Cleared previous test data.")

    # 2. Save messages for separate sessions
    print("\nSaving test messages...")
    save_message("session-a", "user", "Hello, my orders page is failing.")
    save_message("session-a", "assistant", "I am looking into your orders page problem.")
    
    save_message("session-b", "user", "Hi, the dashboard is slow today.")
    save_message("session-b", "assistant", "Let me check the dashboard service status.")

    # 3. Print each conversation separately to verify isolation
    print("\nRetrieving conversation for 'session-a':")
    messages_a = get_messages("session-a")
    for msg in messages_a:
        print(f"  [{msg['role']}]: {msg['content']}")
        
    print("\nRetrieving conversation for 'session-b':")
    messages_b = get_messages("session-b")
    for msg in messages_b:
        print(f"  [{msg['role']}]: {msg['content']}")

    # 4. Critical verification check: Session A must NOT contain Session B's messages
    print("\nVerifying session isolation...")
    session_a_contents = [msg["content"] for msg in messages_a]
    session_b_contents = [msg["content"] for msg in messages_b]
    
    has_leak = any(item in session_a_contents for item in session_b_contents)
    if not has_leak:
        print("  SUCCESS: Conversation history is isolated between sessions.")
    else:
        print("  FAIL: Conversation history leaked between sessions!")

    # 5. Create an incident
    print("\nCreating an incident...")
    inc_id = create_incident("session-a", "Orders page is failing with error ORD-500")
    print(f"  Generated Incident ID: {inc_id}")

    # 6. Add investigation notes
    print("Adding investigation notes...")
    add_investigation_note(inc_id, "check_service_status('orders')", "Status is active, but db connection failed")
    add_investigation_note(inc_id, "search_logs(service='orders')", "Found ORD-500 DB_OPEN_FAILED in log row 43")

    # 7. Retrieve and print incident
    print("\nRetrieving and printing Incident details:")
    incident_details = get_incident(inc_id)
    if incident_details:
        print(f"  Incident ID: {incident_details['incident_id']}")
        print(f"  Session ID:  {incident_details['session_id']}")
        print(f"  Status:      {incident_details['status']}")
        print(f"  Summary:     {incident_details['summary']}")
        print("  Notes:")
        for note in incident_details["notes"]:
            print(f"    - Action: {note['action']}")
            print(f"      Evidence: {note['evidence']}")
    else:
        print("  FAIL: Could not retrieve incident.")
        
    print("\n--- Module 2 Standalone Test Finished ---")
