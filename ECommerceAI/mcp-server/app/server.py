"""
E-Commerce MCP Server entrypoint (using the official Python MCP SDK).

What this file does:
  1) Sends all server logs to stderr (CRITICAL for stdio transport, because stdout carries MCP JSON-RPC)
  2) Builds the FastMCP server instance with a clear name and instructions
  3) Starts the server using the configured transport (default: stdio)

Run standalone (for local checks or when spawned by ai-service):
  python -m app.server
"""

# Cell 1: imports
import logging
import sys

from mcp.server.fastmcp import FastMCP

from app import config
from app.tools import register_category_tools, register_product_tools


# Cell 2: configure logging to stderr ONLY
# Why stderr: in MCP stdio transport, stdout is strictly reserved for JSON-RPC messages.
# Printing or logging to stdout would corrupt the MCP protocol stream.
def configure_logging() -> logging.Logger:
    # Step 1: set the root logger level and write exclusively to sys.stderr
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        stream=sys.stderr,
        force=True,
    )
    return logging.getLogger(__name__)


logger = configure_logging()


# Cell 3: build the FastMCP server instance and register only the approved read-only tools
def create_mcp_server() -> FastMCP:
    # Step 1: create the official FastMCP server with read-only store instructions
    server = FastMCP(
        name=config.MCP_SERVER_NAME,
        instructions=(
            "Read-only E-Commerce catalog MCP server. "
            "Provides live product and category information from the ASP.NET Core backend API."
        ),
    )

    # Step 2: register the three approved read-only catalog tools (strict allowlist)
    register_product_tools(server)
    register_category_tools(server)

    # Step 3: return the configured server instance
    return server


mcp = create_mcp_server()


# Cell 4: run the server over the configured MCP transport
def run_server() -> None:
    # Step 1: validate the configured transport
    transport = config.MCP_TRANSPORT
    if transport != "stdio":
        raise ValueError(
            f"Unsupported MCP_TRANSPORT '{transport}'. Local development uses 'stdio'."
        )

    # Step 2: log startup metadata to stderr (never stdout)
    logger.info(
        "Starting MCP server | name=%s | transport=%s | backend=%s",
        config.MCP_SERVER_NAME,
        transport,
        config.BACKEND_API_BASE_URL,
    )

    # Step 3: start listening for MCP JSON-RPC messages
    mcp.run(transport=transport)


if __name__ == "__main__":
    run_server()
