import os
import json
from typing import Optional, Dict, Any, List
from pathlib import Path
from pydantic import BaseModel, Field
from openai import OpenAI
from dotenv import load_dotenv

# Import database, tools, and rag modules
import database
import tools
import rag

# Load environment variables
load_dotenv()

# Ensure SQLite database tables exist
database.init_db()

# Initialize OpenAI client with Groq-compatible endpoint details
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
)

# Get target Groq model
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama3-8b-8192")


# --- Pydantic Models for Structured LLM Outputs ---

class RouterDecision(BaseModel):
    route: str = Field(description="Must be exactly one of: 'normal_reply', 'document_search', or 'investigate'.")
    service: Optional[str] = Field(default=None, description="The name of the service affected, if any (e.g. 'orders', 'auth').")
    needs_rewrite: bool = Field(default=False, description="True if history is needed to make the query clear or resolve pronouns.")
    reason: Optional[str] = Field(default="", description="Internal reasoning for selecting this route.")


class RewriteResult(BaseModel):
    rewritten_query: str = Field(description="The independent, self-contained search query rewritten based on history.")


class ToolDecision(BaseModel):
    action: str = Field(description="Must be exactly 'tool' (to run a tool) or 'finish' (to provide final diagnosis).")
    tool_name: Optional[str] = Field(default=None, description="Name of the tool from the registry to run.")
    arguments: Optional[Dict[str, Any]] = Field(default=None, description="Arguments to pass to the tool.")
    reason: Optional[str] = Field(default="", description="Troubleshooting rationale for this decision.")


class DiagnosisResult(BaseModel):
    answer: str = Field(default="", description="The final user-facing answer. Report the checks made, evidence found, and root cause or fix. If evidence is insufficient, state so clearly.")
    incident_status: str = Field(default="investigating", description="Must be exactly one of: 'open', 'investigating', or 'resolved'.")
    notes: Optional[str] = Field(default="", description="Technical operational notes or suggestions for future troubleshooting.")


# --- JSON LLM Request Handler ---

def call_llm_json(system_prompt: str, user_prompt: str, response_model, example_json: str):
    """
    Queries Groq requesting a JSON response and validates it against a Pydantic model.
    Using a concrete example_json format prevents smaller LLMs from outputting schema metadata.
    Retries once on validation failure before raising a controlled RuntimeError.
    """
    messages = [
        {
            "role": "system", 
            "content": f"{system_prompt}\n\nIMPORTANT: You must return a valid JSON object matching this exact format:\n{example_json}\n\nReturn ONLY a single JSON object. Every field must have a value — do not use null."
        },
        {"role": "user", "content": user_prompt}
    ]
    
    last_error = None
    # Try up to 3 times with increasing temperature
    for attempt, temp in enumerate([0.0, 0.1, 0.2], start=1):
        try:
            completion = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=temp
            )
            response_text = completion.choices[0].message.content
            return response_model.model_validate_json(response_text)
        except Exception as e:
            last_error = e
            print(f"Groq JSON call attempt {attempt} failed: {e}")
    
    raise RuntimeError(f"Failed to generate valid structured JSON from LLM after 3 attempts. Last error: {last_error}")


# --- Route Execution Implementations ---

def route_request(message: str, history: List[Dict[str, str]]) -> RouterDecision:
    """
    Classifies the user message into one of three routes.
    """
    system_prompt = (
        "You are the routing component of a ParcelPilot support assistant.\n"
        "Your task is to classify the user's message into one of three routes:\n"
        "1. 'normal_reply': Greetings, polite expressions, small talk, or general chat (e.g. 'Hello', 'Thanks').\n"
        "2. 'document_search': General conceptual questions about the system, runbooks, or error codes (e.g. 'What does TRK-409 mean?', 'Where is the API reference?').\n"
        "3. 'investigate': Reports of active service malfunctions, outages, error messages, slowness, or unusual system symptoms (e.g. 'The orders page keeps returning an error', 'Login is slow', 'ParcelPilot is making my laptop battery drain quickly')."
    )
    
    example_json = (
        "{\n"
        "  \"route\": \"investigate\",\n"
        "  \"service\": \"orders\",\n"
        "  \"needs_rewrite\": false,\n"
        "  \"reason\": \"The user reports an active orders page error.\"\n"
        "}"
    )
    
    # Format history as context for the routing choice
    history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in history])
    user_prompt = f"Conversation History:\n{history_str}\n\nUser Message: {message}"
    
    return call_llm_json(system_prompt, user_prompt, RouterDecision, example_json)


def rewrite_query(message: str, history: List[Dict[str, str]]) -> str:
    """
    Uses conversation history to rewrite a follow-up query into a standalone query.
    """
    if not history:
        return message

    system_prompt = (
        "You are an AI rewrite assistant. Your task is to rewrite the user's latest message "
        "into a single self-contained, descriptive search query using the conversation history to resolve pronouns "
        "and preserve context (e.g. error codes, service names, etc.). Do not answer the query, just output the rewritten query."
    )
    
    example_json = (
        "{\n"
        "  \"rewritten_query\": \"How do I resolve a service status degraded error ORD-409 in ParcelPilot?\"\n"
        "}"
    )
    
    history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in history])
    user_prompt = f"Conversation History:\n{history_str}\n\nNew Message: {message}"
    
    try:
        result = call_llm_json(system_prompt, user_prompt, RewriteResult, example_json)
        return result.rewritten_query
    except Exception as e:
        print(f"Warning: query rewriting failed ({e}). Using original message.")
        return message


def generate_normal_reply(message: str, history: List[Dict[str, str]]) -> str:
    """
    Generates a simple chat response for greetings/chat without tools.
    """
    system_prompt = (
        "You are a friendly, professional AI support assistant for ParcelPilot.\n"
        "Respond politely. Do not simulate diagnostics, do not check tools, and do not invent platform status information.\n"
        "If the user asks about system outages or technical issues in this chat, guide them to describe the issue so you can troubleshoot it."
    )
    
    messages = [{"role": "system", "content": system_prompt}]
    for msg in history:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": message})
    
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0.5
    )
    return completion.choices[0].message.content.strip()


def generate_document_answer(query: str, search_results: List[Dict[str, Any]]) -> str:
    """
    Answers conceptual support questions based purely on retrieved RAG documents.
    """
    system_prompt = (
        "You are an AI support specialist for ParcelPilot.\n"
        "Your task is to answer the user's question using ONLY the provided search results.\n"
        "Do not invent details or assume anything not mentioned. Cite the sources (such as document filename and page numbers) "
        "in your answer. If the documents do not contain the answer, say so clearly."
    )
    
    results_str = ""
    for idx, r in enumerate(search_results, start=1):
        results_str += f"\n[{idx}] Source: {r['source']} (Page {r['page']})\nContent: {r['content']}\n"
        
    user_prompt = f"Query: {query}\n\nDocuments:\n{results_str}\n\nAnswer:"
    
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2
    )
    return completion.choices[0].message.content.strip()


def decide_tool(
    message: str,
    history: List[Dict[str, str]],
    actions_taken: List[str],
    evidence: List[str]
) -> ToolDecision:
    """
    Chooses the next troubleshooting tool to run, or decides to finish.
    """
    system_prompt = (
        "You are an expert systems troubleshooter diagnosing issues on the ParcelPilot platform.\n"
        "Your job is to identify the root cause of the reported issue. You can run one tool at a time.\n\n"
        "Available Tools:\n"
        "1. 'search_support_docs' (arguments: query: str, top_k: int)\n"
        "   Use to search reference docs, system dependency maps, and runbooks.\n"
        "2. 'check_service_status' (arguments: service: str)\n"
        "   Use to inspect current live status (healthy/degraded/outage) and configuration variables of a service.\n"
        "3. 'search_logs' (arguments: service: str [optional], error_code: str [optional], keyword: str [optional], limit: int [optional])\n"
        "   Use to search through execution logs. Do not query blindly; always filter by service or code.\n"
        "4. 'search_previous_incidents' (arguments: query: str, top_k: int)\n"
        "   Use to retrieve historical incident summaries for similar issues.\n\n"
        "CRITICAL RULES:\n"
        "- Choose action='tool' to run a tool, or action='finish' if you have collected sufficient evidence or cannot gather more.\n"
        "- DO NOT call the exact same tool with the exact same arguments twice.\n"
        "- Do not make up information. Use only the evidence provided by the tool outputs."
    )
    
    example_json = (
        "{\n"
        "  \"action\": \"tool\",\n"
        "  \"tool_name\": \"check_service_status\",\n"
        "  \"arguments\": {\"service\": \"orders\"},\n"
        "  \"reason\": \"Checking status of the orders service to inspect live status.\"\n"
        "}"
    )
    
    history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in history])
    steps_str = ""
    for idx, (act, ev) in enumerate(zip(actions_taken, evidence), 1):
        steps_str += f"\nStep {idx}:\nAction: {act}\nObservation: {ev}\n"
        
    user_prompt = (
        f"Original User Request: {message}\n\n"
        f"Conversation History:\n{history_str}\n\n"
        f"Diagnostic checks performed so far:\n{steps_str}\n\n"
        f"Determine the next action."
    )
    
    return call_llm_json(system_prompt, user_prompt, ToolDecision, example_json)


def generate_diagnosis(
    message: str,
    history: List[Dict[str, str]],
    actions_taken: List[str],
    evidence: List[str]
) -> DiagnosisResult:
    """
    Synthesizes the final diagnostic answer based on gathered evidence.
    """
    system_prompt = (
        "You are an expert systems troubleshooter diagnosing issues on the ParcelPilot platform.\n"
        "Write the final diagnosis report for the user and system operator.\n\n"
        "CRITICAL RULES:\n"
        "1. Do NOT invent evidence. Use ONLY the facts retrieved by the diagnostic tools. Do not speculate.\n"
        "2. If the evidence is insufficient to diagnose the root cause, clearly state that there is insufficient evidence to make a confirmed diagnosis, and do not make up a cause.\n"
        "3. A possible cause is not the same as a confirmed diagnosis. Keep your tone objective, professional, and evidence-based.\n"
        "4. If you run status checks and logs for an issue (such as laptop battery drain) and find no mention of it or no failing services, state that you have no diagnostic evidence linking the application to this problem.\n"
        "5. Summarize what checks you performed, what evidence was found, and what steps should be taken to resolve the issue."
    )
    
    example_json = (
        "{\n"
        "  \"answer\": \"Based on service checks, there is no evidence indicating a service failure. The logs do not show any related issues.\",\n"
        "  \"incident_status\": \"open\",\n"
        "  \"notes\": \"No failing services or error logs found for this query.\"\n"
        "}"
    )
    
    history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in history])
    steps_str = ""
    for idx, (act, ev) in enumerate(zip(actions_taken, evidence), 1):
        steps_str += f"\nStep {idx}:\nAction: {act}\nObservation: {ev}\n"
        
    user_prompt = (
        f"Original User Request: {message}\n\n"
        f"Conversation History:\n{history_str}\n\n"
        f"Troubleshooting Steps Performed:\n{steps_str}\n\n"
        f"Provide your final diagnostic output."
    )
    
    return call_llm_json(system_prompt, user_prompt, DiagnosisResult, example_json)


# --- Central API Function ---

def process_chat(session_id: str, message: str, incident_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Processes a chat message for a session, routes it, executes tools if in investigation route,
    saves the conversation messages and incident/notes to SQLite, and returns a ChatResponse dictionary.
    """
    # 1. Retrieve prior conversation history
    history = database.get_messages(session_id, limit=12)
    
    # 2. Save the incoming user message
    database.save_message(session_id, "user", message)
    
    # 3. Classify request route
    router_res = route_request(message, history)
    
    # Initialize response fields
    answer = ""
    actions_taken = []
    evidence = []
    incident_status = None
    notes = None
    resolved_incident_id = None

    if router_res.route == "normal_reply":
        # Route 1: Normal Reply
        answer = generate_normal_reply(message, history)
        
    elif router_res.route == "document_search":
        # Route 2: Document Search
        query_to_search = message
        if router_res.needs_rewrite:
            query_to_search = rewrite_query(message, history)
            
        search_results = rag.search_support_docs(query_to_search, k=5)
        answer = generate_document_answer(query_to_search, search_results)
        
        actions_taken = ["search_support_docs"]
        evidence = [
            f"Source: {res['source']} (Page {res['page']}): {res['content'][:150]}..." 
            for res in search_results
        ]
        
    elif router_res.route == "investigate":
        # Route 3: Investigation
        # Create or load incident
        if incident_id and database.incident_belongs_to_session(incident_id, session_id):
            resolved_incident_id = incident_id
        else:
            resolved_incident_id = database.create_incident(session_id, summary=message)

        # Apply query rewriting if needed for follow-up investigations
        query_context = message
        if router_res.needs_rewrite:
            query_context = rewrite_query(message, history)

        MAX_TOOL_STEPS = 5
        called_tools = set()

        # Multi-tool diagnostic loop
        for step in range(MAX_TOOL_STEPS):
            decision = decide_tool(query_context, history, actions_taken, evidence)
            
            if decision.action == "finish":
                break
                
            if decision.action == "tool" and decision.tool_name:
                # Format arguments safely
                args = decision.arguments or {}
                
                # Check for duplicate tool calls to prevent infinite loops
                call_key = (decision.tool_name, json.dumps(args, sort_keys=True))
                if call_key in called_tools:
                    print(f"Skipping duplicate tool call: {decision.tool_name} with arguments {args}")
                    break
                called_tools.add(call_key)
                
                # Execute the tool
                try:
                    tool_output = tools.run_tool(decision.tool_name, args)
                    tool_output_str = json.dumps(tool_output)
                except Exception as err:
                    tool_output_str = json.dumps({"error": f"Tool execution failed: {err}"})

                # Log the step
                action_desc = f"{decision.tool_name}({args})"
                actions_taken.append(action_desc)
                evidence.append(tool_output_str)

                # Persist investigation note in SQLite
                database.add_investigation_note(resolved_incident_id, action_desc, tool_output_str)

        # Generate final diagnosis report
        diagnosis = generate_diagnosis(query_context, history, actions_taken, evidence)
        
        answer = diagnosis.answer
        incident_status = diagnosis.incident_status
        notes = diagnosis.notes

        # Persist final incident state in SQLite
        database.update_incident(resolved_incident_id, status=incident_status, summary=answer)
        
    # 4. Save the generated assistant message
    database.save_message(session_id, "assistant", answer)

    return {
        "answer": answer,
        "actions_taken": actions_taken,
        "evidence": evidence,
        "incident_status": incident_status,
        "notes": notes,
        "incident_id": resolved_incident_id
    }


if __name__ == "__main__":
    print("--- Starting Module 4 Standalone Test (ai.py) ---")
    print("Beginning interactive diagnostic loop. Type 'exit' to quit.")
    
    # We will simulate a conversation loop. We keep track of the incident ID
    # across turns to test history-aware investigation.
    session_id = "test-session-local"
    current_incident_id = None
    
    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.strip().lower() == "exit":
                print("Exiting loop.")
                break
                
            if not user_input.strip():
                continue
                
            print("Processing response...")
            response = process_chat(
                session_id=session_id, 
                message=user_input, 
                incident_id=current_incident_id
            )
            
            # Print response
            print(f"\n[Agent Answer]:\n{response['answer']}")
            print(f"\n[Actions Taken]: {response['actions_taken']}")
            print(f"[Incident ID]:   {response['incident_id']}")
            print(f"[Incident Status]: {response['incident_status']}")
            print(f"[Internal Notes]: {response['notes']}")
            
            # Carry over active incident ID for follow-up questions
            if response.get("incident_id"):
                current_incident_id = response["incident_id"]
                
        except KeyboardInterrupt:
            print("\nExiting loop.")
            break
        except Exception as e:
            print(f"\nAn error occurred: {e}")
            
    print("\n--- Module 4 Standalone Test Finished ---")
