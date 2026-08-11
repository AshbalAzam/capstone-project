# ParcelPilot Support Troubleshooting Agent

An AI-powered support troubleshooting agent for ParcelPilot, a fictional SaaS platform. The agent uses service logs, status snapshots, runbooks, documentation, and historical incidents to help diagnose and resolve issues.

## Project Structure
- `rag.py`: Load, index, and query supporting assets (docs, runbooks, incidents) using ChromaDB and HuggingFace Embeddings.
- `database.py`: Store session history and incidents using SQLite.
- `tools.py`: Helper functions to retrieve logs, service status, and document/incident details.
- `ai.py`: Manage LLM routing, query rewriting, tool looping, and final diagnostics using Groq.
- `main.py`: FastAPI application exposing the agent endpoints.

## Development Branch Workflow
- `main`: Production-ready code
- `feature/rag-retrieval`: Module 1 (RAG system)
- `feature/agent-api`: Modules 2, 3, 4, 5 (Database, Tools, AI Agent, FastAPI)
- `feature/tests-ci-docs`: CI validation, documentation, and final system testing
