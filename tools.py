import os
import requests
import json
import subprocess
import sys
import tempfile
from config import TAVILY_API_KEY, PROJECT_ROOT

def tavily_search(query: str, search_depth: str = "basic") -> str:
    """Search the web using Tavily API."""
    if not query:
        return "Error: Missing required argument 'query' for tavily_search."
    if not TAVILY_API_KEY:
        return "Error: TAVILY_API_KEY is not set in environment or .env file."
    
    url = "https://api.tavily.com/search"
    headers = {"Content-Type": "application/json"}
    data = {
        "api_key": TAVILY_API_KEY,
        "query": query,
        "search_depth": search_depth,
        "include_answer": True
    }
    
    try:
        response = requests.post(url, headers=headers, json=data, timeout=30)
        if response.status_code != 200:
            return f"Error: Tavily API returned status code {response.status_code}: {response.text}"
        
        result = response.json()
        answer = result.get("answer", "")
        results = result.get("results", [])
        
        output = []
        if answer:
            output.append(f"Answer Summary: {answer}\n")
        
        output.append("Search Results:")
        for idx, res in enumerate(results, 1):
            output.append(f"{idx}. Title: {res.get('title')}\n   URL: {res.get('url')}\n   Snippet: {res.get('content')}\n")
            
        return "\n".join(output)
    except Exception as e:
        return f"Error performing Tavily search: {str(e)}"

def _resolve_path(filepath: str) -> str:
    if not filepath or not isinstance(filepath, str):
        return None
    resolved = os.path.abspath(os.path.normpath(filepath))
    if not resolved.startswith(PROJECT_ROOT):
        return None
    return resolved

def read_file(filepath: str) -> str:
    """Read contents of a local file (restricted to project directory)."""
    if not filepath:
        return "Error: Missing required argument 'filepath' (or 'file_path'/'filename') for read_file."
    resolved = _resolve_path(filepath)
    if resolved is None:
        return f"Error: Access denied - path '{filepath}' is outside the project directory."
    try:
        with open(resolved, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"Error reading file {filepath}: {str(e)}"

def write_file(filepath: str, content: str) -> str:
    """Write or overwrite content to a local file (restricted to project directory)."""
    if not filepath:
        return "Error: Missing required argument 'filepath' (or 'file_path'/'filename') for write_file."
    if not content:
        return "Error: Missing required argument 'content' for write_file."
    resolved = _resolve_path(filepath)
    if resolved is None:
        return f"Error: Access denied - path '{filepath}' is outside the project directory."
    try:
        os.makedirs(os.path.dirname(resolved), exist_ok=True)
        with open(resolved, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully wrote to file {filepath}"
    except Exception as e:
        return f"Error writing to file {filepath}: {str(e)}"

def list_directory(dirpath: str = ".") -> str:
    """List all files and folders in a local directory (restricted to project directory)."""
    if not dirpath:
        dirpath = "."
    resolved = _resolve_path(dirpath)
    if resolved is None:
        return f"Error: Access denied - path '{dirpath}' is outside the project directory."
    try:
        items = os.listdir(resolved)
        result = []
        for item in items:
            full_path = os.path.join(resolved, item)
            is_dir = os.path.isdir(full_path)
            prefix = "[DIR] " if is_dir else "[FILE]"
            result.append(f"{prefix} {item}")
        return "\n".join(result) if result else "Directory is empty."
    except Exception as e:
        return f"Error listing directory {dirpath}: {str(e)}"

def execute_python(code: str) -> str:
    """Execute python code in a subprocess and return stdout and stderr."""
    temp_file = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
            f.write(code)
            temp_file = f.name

        result = subprocess.run(
            [sys.executable, temp_file],
            capture_output=True,
            text=True,
            timeout=30
        )

        output = []
        if result.stdout:
            output.append(f"STDOUT:\n{result.stdout}")
        if result.stderr:
            output.append(f"STDERR:\n{result.stderr}")

        if not output:
            return "Code executed successfully with no output."

        return "\n".join(output)
    except subprocess.TimeoutExpired:
        return "Error: Execution timed out (exceeded 30 seconds)."
    except Exception as e:
        return f"Error executing Python code: {str(e)}"
    finally:
        if temp_file and os.path.exists(temp_file):
            try:
                os.remove(temp_file)
            except Exception:
                pass

# Schema definition of tools for the MPG / Planner
AVAILABLE_TOOLS_SCHEMA = [
    {
        "name": "tavily_search",
        "description": "Search the web for up-to-date information.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query."}
            },
            "required": ["query"]
        }
    },
    {
        "name": "read_file",
        "description": "Read file contents from the local filesystem. Use the parameter name 'filepath' (not file_path).",
        "parameters": {
            "type": "object",
            "properties": {
                "filepath": {"type": "string", "description": "Absolute or relative path to the file."}
            },
            "required": ["filepath"]
        }
    },
    {
        "name": "write_file",
        "description": "Write or overwrite content to a local file. Use the parameter name 'filepath' (not file_path).",
        "parameters": {
            "type": "object",
            "properties": {
                "filepath": {"type": "string", "description": "Absolute or relative path to the file."},
                "content": {"type": "string", "description": "The contents to write."}
            },
            "required": ["filepath", "content"]
        }
    },
    {
        "name": "list_directory",
        "description": "List files and folders in a local directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "dirpath": {"type": "string", "description": "Directory path (default current dir '.' )"}
            }
        }
    },
    {
        "name": "execute_python",
        "description": "Execute arbitrary python code. Useful for math, scripting, or local verification tests.",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "The python code block to execute."}
            },
            "required": ["code"]
        }
    }
]

def _arg(args: dict, *names: str):
    """Get the first present arg from a list of possible names."""
    for name in names:
        if name in args:
            return args[name]
    return None

def _resolve_filepath(args: dict) -> str:
    """Resolve a file path from args, handling 'filename' + 'path' combos."""
    fp = _arg(args, "filepath", "file_path", "filename", "file_name", "path")
    if fp is None:
        return None
    # If 'path' is a directory and 'filename' is also given, join them
    filename = args.get("filename")
    path_val = args.get("path")
    if filename and path_val and path_val != fp and not path_val.endswith(".txt"):
        return os.path.join(path_val, filename)
    return fp

def call_tool(name: str, args: dict) -> str:
    """Router to execute tools by name."""
    if name == "tavily_search":
        return tavily_search(_arg(args, "query"), _arg(args, "search_depth") or "basic")
    elif name == "read_file":
        return read_file(_resolve_filepath(args))
    elif name == "write_file":
        return write_file(_resolve_filepath(args), _arg(args, "content", "text", "data"))
    elif name == "list_directory":
        return list_directory(_arg(args, "dirpath", "dir_path", "directory", "path") or ".")
    elif name == "execute_python":
        return execute_python(_arg(args, "code", "python_code", "script"))
    else:
        return f"Error: Tool '{name}' not found."
