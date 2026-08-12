import os
import json
from typing import Optional, List, Any
from pathlib import Path
from pydantic import BaseModel, Field, field_validator
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from dotenv import load_dotenv

import ai
import database
import tools as tools_module

# Load environment variables
load_dotenv()

# --- FastAPI Application ---

app = FastAPI(
    title="ParcelPilot Support Troubleshooting Agent",
    description="AI-powered support agent for diagnosing and resolving ParcelPilot platform issues.",
    version="0.1.0"
)

# Ensure database tables are initialized on startup
database.init_db()

# Build vector store on startup so first query is fast
import rag
rag.build_vector_store()


# --- Pydantic Request/Response Models ---

class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, description="Unique session identifier.")
    message: str = Field(..., min_length=1, description="The user's message.")
    incident_id: Optional[str] = Field(default=None, description="Optional existing incident ID to continue investigating.")


class ChatResponse(BaseModel):
    answer: str = Field(description="The agent's response to the user.")
    actions_taken: List[str] = Field(default_factory=list, description="List of diagnostic actions performed.")
    evidence: List[Any] = Field(default_factory=list, description="Evidence collected during investigation.")
    incident_status: Optional[str] = Field(default=None, description="Status of the related incident if applicable.")
    notes: Optional[str] = Field(default=None, description="Internal troubleshooting notes.")
    incident_id: Optional[str] = Field(default=None, description="The incident ID if an investigation was triggered.")


# --- Endpoint 1: POST /chat ---

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    Send a message to the ParcelPilot troubleshooting agent.
    The agent will route the request, run diagnostic tools if needed,
    and return a structured response.
    """
    try:
        result = ai.process_chat(
            session_id=request.session_id,
            message=request.message,
            incident_id=request.incident_id
        )
        return ChatResponse(**result)
    except RuntimeError as e:
        # LLM structured output failed after retries
        raise HTTPException(status_code=502, detail=f"LLM structured output failed: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


# --- Endpoint 2: GET /incidents/{incident_id} ---

@app.get("/incidents/{incident_id}")
def get_incident(incident_id: str):
    """
    Retrieve the details of a specific incident by its ID.
    Returns 404 if the incident does not exist.
    """
    incident = database.get_incident(incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return incident


# --- Endpoint 3: GET /services/status ---

@app.get("/services/status")
def get_services_status():
    """
    Returns the current service status from the active snapshot file.
    """
    snapshot_filename = os.getenv("ACTIVE_SNAPSHOT", "01_normal_service_status.json")
    base_dir = Path(__file__).resolve().parent
    snapshot_path = base_dir / "supporting_assets" / "snapshots" / snapshot_filename

    if not snapshot_path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Service status snapshot file '{snapshot_filename}' not found."
        )

    try:
        with open(snapshot_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Failed to read service status snapshot: {str(e)}"
        )


# --- Endpoint 4: GET /health ---

@app.get("/health")
def health_check():
    """
    Simple health check endpoint.
    """
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
