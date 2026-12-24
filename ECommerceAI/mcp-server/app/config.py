"""
Simple settings for the E-Commerce MCP Server.

1) Load mcp-server/.env (even if started from another folder)
2) Read values with os.getenv
3) Fall back to safe defaults for local development
"""

# Cell 1: imports
import os
from pathlib import Path

from dotenv import load_dotenv

# Cell 2: load local .env file inside mcp-server/ (if present)
# Why explicit path: when ai-service launches this server as a subprocess,
# the current working directory may be ai-service/ instead of mcp-server/.
_SERVER_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(_SERVER_ROOT / ".env")

# Cell 3: ASP.NET Core backend API settings
# Why rstrip("/"): keeps URL joining clean (e.g. http://localhost:5006 + /api/products)
BACKEND_API_BASE_URL = os.getenv("BACKEND_API_BASE_URL", "http://localhost:5006").rstrip("/")
BACKEND_API_TIMEOUT_SECONDS = float(os.getenv("BACKEND_API_TIMEOUT_SECONDS", "10"))

# Cell 4: MCP server settings
# Why stdio: ai-service can launch and manage this server cleanly as a local subprocess
MCP_SERVER_NAME = os.getenv("MCP_SERVER_NAME", "ecommerce-mcp-server")
MCP_TRANSPORT = os.getenv("MCP_TRANSPORT", "stdio").strip().lower()
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# Cell 5: safe pagination limits for tool responses
# Why cap at 20 (even though backend allows 50): keeps tool payloads small for llama3.2:3b
DEFAULT_PAGE_SIZE = int(os.getenv("DEFAULT_PAGE_SIZE", "10"))
MAX_PAGE_SIZE = int(os.getenv("MAX_PAGE_SIZE", "20"))
