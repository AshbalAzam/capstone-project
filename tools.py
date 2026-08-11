import os
import csv
import json
from pathlib import Path
from dotenv import load_dotenv

# Import the similarity search function from rag.py to avoid code duplication
from rag import search_support_docs

# Load environment variables
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
SUPPORTING_ASSETS_DIR = BASE_DIR / "supporting_assets"


def search_support_docs_tool(query, top_k=5):
    """
    Tool to search general documentation and operations handbooks.
    Uses the similarity search function from rag.py.
    """
    # Force top_k to be an integer in case it comes as a string
    try:
        k_val = int(top_k)
    except (ValueError, TypeError):
        k_val = 5
        
    return search_support_docs(query, k=k_val)


def check_service_status(service):
    """
    Tool to check the current operational status of a service (e.g., 'orders', 'auth').
    It reads the active JSON snapshot file specified in the ACTIVE_SNAPSHOT env variable.
    """
    snapshot_filename = os.getenv("ACTIVE_SNAPSHOT", "01_normal_service_status.json")
    snapshot_path = SUPPORTING_ASSETS_DIR / "snapshots" / snapshot_filename

    if not snapshot_path.exists():
        return {"error": f"Snapshot file '{snapshot_filename}' not found at {snapshot_path}."}

    try:
        with open(snapshot_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        services = data.get("services", [])
        configuration = data.get("configuration", {})

        # Search for the requested service (case-insensitive)
        target_service = None
        for s in services:
            if s.get("name", "").lower() == service.lower():
                target_service = s
                break

        if target_service:
            # Return status details along with configuration values for complete diagnostic context
            return {
                "service": target_service.get("name"),
                "status": target_service.get("status"),
                "latency_ms": target_service.get("latency_ms"),
                "snapshot_id": data.get("snapshot_id"),
                "captured_at": data.get("captured_at"),
                "configuration": configuration
            }
        else:
            return {
                "error": f"Service '{service}' not found in status snapshot.",
                "available_services": [s.get("name") for s in services]
            }

    except Exception as e:
        return {"error": f"Failed to read service status snapshot: {str(e)}"}


def search_logs(service=None, error_code=None, keyword=None, limit=10):
    """
    Tool to search system execution logs. Filters rows by service, error code,
    or general keywords, and limits the output to avoid overloading the context.
    """
    logs_file_path = SUPPORTING_ASSETS_DIR / "logs" / "parcelpilot_logs_1500.csv"
    if not logs_file_path.exists():
        return {"error": f"Logs file not found at {logs_file_path}."}

    # Ensure limit is an integer
    try:
        limit_val = int(limit)
    except (ValueError, TypeError):
        limit_val = 10

    results = []
    try:
        with open(logs_file_path, mode="r", encoding="utf-8") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                # 1. Filter by service if specified
                if service and row.get("service", "").lower() != service.lower():
                    continue

                # 2. Filter by error code if specified (mapped to the 'code' column in CSV)
                if error_code and row.get("code", "").lower() != error_code.lower():
                    continue

                # 3. Filter by keyword if specified (scans endpoint, message, level, or code)
                if keyword:
                    kw = keyword.lower()
                    in_msg = kw in row.get("message", "").lower()
                    in_endpoint = kw in row.get("endpoint", "").lower()
                    in_code = kw in row.get("code", "").lower()
                    in_level = kw in row.get("level", "").lower()
                    if not (in_msg or in_endpoint or in_code or in_level):
                        continue

                results.append(row)

    except Exception as e:
        return {"error": f"Failed to read logs: {str(e)}"}

    # Return the last matches (chronologically newest in the log file)
    return results[-limit_val:]


def search_previous_incidents(query, top_k=3):
    """
    Tool to search historical incidents that might have similar symptoms.
    Reuses search_support_docs but restricts search to the 'incidents' category.
    """
    try:
        k_val = int(top_k)
    except (ValueError, TypeError):
        k_val = 3
        
    return search_support_docs(query, k=k_val, category="incidents")


# Unified registry mapping tool names to python functions
TOOLS = {
    "search_support_docs": search_support_docs_tool,
    "check_service_status": check_service_status,
    "search_logs": search_logs,
    "search_previous_incidents": search_previous_incidents
}


def run_tool(tool_name, arguments):
    """
    Executes a tool from the registry with the provided arguments.
    Raises ValueError if the tool name is invalid or unsupported.
    """
    if tool_name not in TOOLS:
        raise ValueError("Unsupported tool")
        
    tool_func = TOOLS[tool_name]
    return tool_func(**arguments)


if __name__ == "__main__":
    print("--- Starting Module 3 Standalone Test (tools.py) ---")
    
    # 1. Test document search tool
    print("\nTesting: search_support_docs_tool('orders database failure')...")
    docs_res = run_tool("search_support_docs", {"query": "orders database failure", "top_k": 2})
    for idx, d in enumerate(docs_res, start=1):
        print(f"  [{idx}] {d['source']} (Page {d['page']}): {d['content'][:150]}...")

    # 2. Test service status tool
    print("\nTesting: check_service_status('orders')...")
    status_res = run_tool("check_service_status", {"service": "orders"})
    print(f"  Service:      {status_res.get('service')}")
    print(f"  Status:       {status_res.get('status')}")
    print(f"  Latency:      {status_res.get('latency_ms')} ms")
    print(f"  Snapshot ID:  {status_res.get('snapshot_id')}")
    print(f"  DB Config:    ORDERS_DB_PATH = {status_res.get('configuration', {}).get('ORDERS_DB_PATH')}")

    # 3. Test logs search tool
    print("\nTesting: search_logs(service='orders', limit=5)...")
    logs_res = run_tool("search_logs", {"service": "orders", "limit": 5})
    print(f"  Retrieved {len(logs_res)} logs.")
    for idx, log in enumerate(logs_res, start=1):
        print(f"  Log {idx}: [{log['timestamp']}] {log['service']} | {log['level']} | {log['code']} | {log['message']}")

    # 4. Test historical incidents search tool
    print("\nTesting: search_previous_incidents('orders page 500')...")
    inc_res = run_tool("search_previous_incidents", {"query": "orders page 500", "top_k": 2})
    for idx, i in enumerate(inc_res, start=1):
        print(f"  [{idx}] {i['source']} (Score: {i['score']}): {i['content'][:150]}...")

    # 5. Verify invalid tool error behavior
    print("\nTesting invalid tool rejection:")
    try:
        run_tool("invalid_tool_name", {})
        print("  FAIL: Invalid tool was not rejected!")
    except ValueError as err:
        print(f"  SUCCESS: Invalid tool rejected with message: '{err}'")

    print("\n--- Module 3 Standalone Test Finished ---")
