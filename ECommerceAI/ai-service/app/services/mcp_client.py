"""
MCP client adapter for connecting the Python AI service to mcp-server (Phase E).

What this file does:
  1) Builds stdio launch settings for the standalone mcp-server subprocess
  2) Connects over MCP stdio, discovers tools, and converts them to LangChain tools
     using langchain-mcp-adapters (load_mcp_tools)
  3) Enforces a strict read-only tool allowlist (never trusts unexpected tools)
  4) Validates tool inputs and wraps tool outputs inside <tool_data>...</tool_data>
     so the LLM treats external catalog data strictly as facts, not instructions
"""

# Cell 1: imports, logger, and security constants
import asyncio
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Awaitable, Callable

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import McpError

from app import config
from app.observability.cooldown import is_cooled_down, note_dependency_failure, note_dependency_success
from app.observability.deadline import clamp_timeout, remaining_work_seconds
from app.security.tool_audit import audit_fields_from_cleaned_args, log_tool_execution
from app.services.exceptions import McpServiceError, McpUnavailableError
from app.services.order_tools import (
    APPROVED_ORDER_TOOLS,
    format_order_tool_result,
    validate_order_tool_arguments,
)

logger = logging.getLogger(__name__)

# Process-local MCP concurrency gate (stdio subprocesses are expensive)
_mcp_semaphore: asyncio.Semaphore | None = None
_mcp_semaphore_capacity: int | None = None


def get_mcp_semaphore() -> asyncio.Semaphore:
    global _mcp_semaphore, _mcp_semaphore_capacity
    capacity = max(1, int(config.MCP_MAX_INFLIGHT))
    if _mcp_semaphore is None or _mcp_semaphore_capacity != capacity:
        _mcp_semaphore = asyncio.Semaphore(capacity)
        _mcp_semaphore_capacity = capacity
    return _mcp_semaphore


def reset_mcp_semaphore_for_tests() -> None:
    global _mcp_semaphore, _mcp_semaphore_capacity
    _mcp_semaphore = None
    _mcp_semaphore_capacity = None


def mcp_semaphore_locked_count() -> int:
    """How many permits are currently held (for tests)."""
    sem = get_mcp_semaphore()
    capacity = max(1, int(config.MCP_MAX_INFLIGHT))
    return capacity - sem._value  # noqa: SLF001 — test/diagnostic only

# Only these three read-only catalog tools may ever be exposed from the MCP server
APPROVED_MCP_TOOLS = frozenset({"search_products", "get_product_details", "get_categories"})

# Catalog MCP tools + ai-service-bound order tools that may reach the LLM
ALL_APPROVED_TOOLS = APPROVED_MCP_TOOLS | APPROVED_ORDER_TOOLS

MAX_SEARCH_TERM_LENGTH = 200
MAX_PAGE_SIZE = 20
MAX_TOOL_OUTPUT_CHARS = 6000
TOOL_DATA_CLOSE_TAG = "</tool_data>"

# Allowed argument keys per catalog tool (unexpected keys are rejected)
CATALOG_TOOL_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "get_categories": frozenset(),
    "get_product_details": frozenset({"product_id"}),
    "search_products": frozenset({"search_term", "category_id", "page_number", "page_size"}),
}


# Cell 2: locate the Python executable and build StdioServerParameters
def resolve_mcp_python() -> str:
    # Step 1: if the admin configured MCP_SERVER_PYTHON in .env, use it
    if config.MCP_SERVER_PYTHON:
        return config.MCP_SERVER_PYTHON

    # Step 2: prefer the standalone virtual environment inside mcp-server/
    candidates = [
        config.MCP_SERVER_DIR / ".venv" / "Scripts" / "python.exe",
        config.MCP_SERVER_DIR / ".venv" / "bin" / "python",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    # Step 3: fall back to the current Python interpreter
    return sys.executable


def build_mcp_server_params() -> StdioServerParameters:
    # Step 1: check that the mcp-server folder exists before trying to spawn it
    server_dir: Path = config.MCP_SERVER_DIR
    if not server_dir.is_dir():
        raise McpUnavailableError(f"MCP server directory not found: {server_dir}")

    # Step 2: launch `python -m app.server` over stdio inside mcp-server/.
    # The MCP client keeps only a small safe environment for the child, so the
    # parent BACKEND_API_BASE_URL would otherwise be dropped and the child would
    # call http://localhost:5006. Pass the resolved backend URL only.
    return StdioServerParameters(
        command=resolve_mcp_python(),
        args=["-m", "app.server"],
        cwd=str(server_dir),
        env={
            "BACKEND_API_BASE_URL": config.BACKEND_API_BASE_URL,
            "BACKEND_API_TIMEOUT_SECONDS": str(config.BACKEND_API_TIMEOUT_SECONDS),
        },
    )


# Cell 3: keep only approved read-only tools (allowlist check)
def filter_approved_tools(tools: list[BaseTool]) -> list[BaseTool]:
    # Step 1: keep tools in APPROVED_MCP_TOOLS and log if anything unexpected appears
    approved: list[BaseTool] = []
    for tool in tools:
        if tool.name in APPROVED_MCP_TOOLS:
            approved.append(tool)
        else:
            logger.warning("Ignoring unapproved MCP tool advertised by server: %s", tool.name)
    return approved


def select_bound_tools(
    mcp_tools: list[BaseTool],
    order_tools: list[BaseTool] | None = None,
) -> list[BaseTool]:
    """Merge allowlisted catalog MCP tools with ai-service-bound order tools."""
    selected = filter_approved_tools(mcp_tools)
    for tool in order_tools or []:
        if tool.name in APPROVED_ORDER_TOOLS:
            selected.append(tool)
        else:
            logger.warning("Ignoring unapproved order tool: %s", tool.name)
    return selected


# Cell 4: run one async action with a live MCP stdio session and LangChain tools
# Why a callback function instead of keeping a global subprocess:
#   Every call cleanly opens stdio, discovers LangChain tools, runs the work,
#   and closes the subprocess automatically when finished.
async def run_with_mcp_tools(action: Callable[[list[BaseTool]], Awaitable[Any]]) -> Any:
    # Step 1: respect the MCP_ENABLED switch
    if not config.MCP_ENABLED:
        raise McpUnavailableError("MCP integration is disabled.")

    # Step 1b: optional cooldown short-circuit (default off)
    if is_cooled_down("mcp"):
        raise McpUnavailableError("The store catalog tool service is temporarily unavailable.")

    # Step 2: acquire in-flight permit (bounded by remaining chat work deadline)
    semaphore = get_mcp_semaphore()
    acquire_timeout = remaining_work_seconds()
    if acquire_timeout is not None and acquire_timeout <= 0.05:
        raise McpUnavailableError("The store catalog tool service is busy. Please try again.")
    try:
        await asyncio.wait_for(semaphore.acquire(), timeout=acquire_timeout)
    except TimeoutError as error:
        logger.warning("MCP in-flight limit reached or deadline exhausted while waiting for a slot")
        raise McpUnavailableError("The store catalog tool service is busy. Please try again.") from error

    # Step 3: build launch parameters and open the MCP stdio session (always release semaphore)
    server_params = build_mcp_server_params()
    try:
        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                init_timeout = clamp_timeout(config.MCP_TIMEOUT_SECONDS)
                await asyncio.wait_for(session.initialize(), timeout=init_timeout)

                # Step 4: discover MCP tools and convert them to LangChain BaseTool objects
                raw_tools = await asyncio.wait_for(
                    load_mcp_tools(session),
                    timeout=clamp_timeout(config.MCP_TIMEOUT_SECONDS),
                )
                approved_tools = filter_approved_tools(raw_tools)
                logger.info(
                    "Discovered %s approved MCP tool(s): %s",
                    len(approved_tools),
                    [tool.name for tool in approved_tools],
                )

                # Step 5: run the caller's action while the MCP session is alive
                result = await action(approved_tools)
                note_dependency_success("mcp")
                return result
    except McpServiceError:
        note_dependency_failure("mcp")
        raise
    except TimeoutError as error:
        logger.warning("MCP server connection or tool discovery timed out")
        note_dependency_failure("mcp")
        raise McpUnavailableError("The store catalog tool service timed out.") from error
    except (FileNotFoundError, OSError) as error:
        logger.error("Could not start MCP server process: %s", error)
        note_dependency_failure("mcp")
        raise McpUnavailableError("Could not start the store catalog tool service.") from error
    except McpError as error:
        logger.error("MCP protocol error: %s", error)
        note_dependency_failure("mcp")
        raise McpServiceError("The store catalog tool service returned a protocol error.") from error
    finally:
        semaphore.release()


# Cell 5: convenience helper to discover currently available approved tool names
async def discover_mcp_tool_names() -> list[str]:
    async def collect_names(tools: list[BaseTool]) -> list[str]:
        return [tool.name for tool in tools]

    return await run_with_mcp_tools(collect_names)


# Cell 6: validate tool arguments before invoking MCP (defense in depth for small LLMs)
def parse_positive_int(value: Any, field_name: str, *, allow_none: bool = False) -> tuple[int | None, str | None]:
    # Step 1: handle optional empty values (small models sometimes send "" or None)
    if value is None or (isinstance(value, str) and not value.strip()):
        if allow_none:
            return None, None
        return None, f"{field_name} is required and must be a positive integer."

    # Step 2: reject booleans (in Python isinstance(True, int) is True)
    if isinstance(value, bool):
        return None, f"{field_name} must be a positive integer."

    # Step 3: accept int or clean numeric string (e.g. "1" -> 1)
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and value.strip().isdigit():
        parsed = int(value.strip())
    else:
        return None, f"{field_name} must be a positive integer."

    # Step 4: enforce >= 1
    if parsed < 1:
        return None, f"{field_name} must be at least 1."
    return parsed, None


def reject_unexpected_argument_keys(
    args: dict,
    allowed_keys: frozenset[str],
) -> str | None:
    # Step 1: find keys the schema does not allow
    unexpected = sorted(str(key) for key in args.keys() if str(key) not in allowed_keys)
    if not unexpected:
        return None
    # Step 2: clear validation error (do not echo values)
    return f"Unexpected argument(s): {', '.join(unexpected)}."


def validate_tool_arguments(tool_name: str, raw_args: Any) -> tuple[dict | None, str | None]:
    # Step 1: tool arguments must be a dictionary
    args = {} if raw_args is None else raw_args
    if not isinstance(args, dict):
        return None, "Tool arguments must be a JSON object."

    # Step 2: reject unexpected keys before reading values
    allowed = CATALOG_TOOL_ALLOWED_KEYS.get(tool_name)
    if allowed is None:
        return None, f"Tool '{tool_name}' is not approved."
    unexpected_error = reject_unexpected_argument_keys(args, allowed)
    if unexpected_error:
        return None, unexpected_error

    # Step 3: get_categories takes no parameters
    if tool_name == "get_categories":
        return {}, None

    # Step 4: get_product_details requires a positive integer product_id
    if tool_name == "get_product_details":
        product_id, err = parse_positive_int(args.get("product_id"), "product_id", allow_none=False)
        if err:
            return None, err
        return {"product_id": product_id}, None

    # Step 5: search_products validates search_term, category_id, page_number, page_size
    if tool_name == "search_products":
        raw_term = args.get("search_term", "")
        if raw_term is None:
            raw_term = ""
        if not isinstance(raw_term, str):
            return None, "search_term must be a string."
        search_term = raw_term.strip()
        if len(search_term) > MAX_SEARCH_TERM_LENGTH:
            return None, f"search_term cannot exceed {MAX_SEARCH_TERM_LENGTH} characters."

        category_id, err = parse_positive_int(args.get("category_id"), "category_id", allow_none=True)
        if err:
            return None, err

        page_number, err = parse_positive_int(
            args.get("page_number", 1), "page_number", allow_none=False
        )
        if err:
            return None, err

        page_size, err = parse_positive_int(
            args.get("page_size", 10), "page_size", allow_none=False
        )
        if err:
            return None, err
        if page_size is not None and page_size > MAX_PAGE_SIZE:
            return None, f"page_size cannot exceed {MAX_PAGE_SIZE}."

        cleaned: dict[str, Any] = {
            "search_term": search_term,
            "page_number": page_number,
            "page_size": page_size,
        }
        if category_id is not None:
            cleaned["category_id"] = category_id
        return cleaned, None

    return None, f"Tool '{tool_name}' is not approved."


# Cell 7: extract, bound, and frame tool output as untrusted external data
def extract_tool_text(raw_output: Any) -> str:
    # Step 1: langchain-mcp-adapters can return a string, a (content, artifact) tuple, or content blocks
    if isinstance(raw_output, tuple) and raw_output:
        raw_output = raw_output[0]

    if isinstance(raw_output, str):
        text = raw_output.strip()
    elif isinstance(raw_output, list):
        parts: list[str] = []
        for item in raw_output:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
        text = "\n".join(parts).strip()
    elif isinstance(raw_output, dict):
        text = json.dumps(raw_output, ensure_ascii=False)
    else:
        text = str(raw_output).strip()

    # Step 2: cap huge payloads so the model prompt stays bounded
    if len(text) > MAX_TOOL_OUTPUT_CHARS:
        text = text[:MAX_TOOL_OUTPUT_CHARS].rstrip() + "..."
    return text


def wrap_untrusted_tool_data(tool_name: str, text: str) -> str:
    # Step 1: strip any closing tag from external data so it cannot break out of the block
    safe_text = text.replace(TOOL_DATA_CLOSE_TAG, "")

    # Step 2: wrap inside an explicit data block (same prompt-injection defense used in rag_chain.py)
    return f'<tool_data tool="{tool_name}">\n{safe_text}\n</tool_data>'


# Cell 8: validate and execute one approved tool call safely (catalog MCP or order tools)
async def execute_approved_tool(
    tool_name: str,
    tool_args: Any,
    tools_by_name: dict[str, BaseTool],
) -> dict[str, Any]:
    started = time.perf_counter()

    def _elapsed_ms() -> float:
        return round((time.perf_counter() - started) * 1000.0, 3)

    def _pack(
        ok: bool,
        content: str,
        raw_text: str,
        *,
        outcome: str,
        name: str | None = None,
    ) -> dict[str, Any]:
        return {
            "ok": ok,
            "tool_name": name if name is not None else tool_name,
            "content": content,
            "raw_text": raw_text,
            "duration_ms": _elapsed_ms(),
            "outcome": outcome,
        }

    def _audit(outcome: str, ok: bool, cleaned: dict | None = None) -> None:
        fields = audit_fields_from_cleaned_args(tool_name, cleaned)
        log_tool_execution(
            tool_name=tool_name,
            outcome=outcome,
            ok=ok,
            arg_keys=fields.get("arg_keys"),
            order_id=fields.get("order_id"),
            page=fields.get("page"),
            page_size=fields.get("page_size"),
            duration_ms=_elapsed_ms(),
        )

    # Step 1: block unapproved or unknown tool names emitted by the model
    if tool_name not in ALL_APPROVED_TOOLS or tool_name not in tools_by_name:
        logger.warning("Blocked call to unapproved or unknown tool: %s", tool_name)
        message = (
            f"Tool '{tool_name}' is not available. "
            "Only approved catalog and order tools may be used."
        )
        _audit("blocked", False)
        return _pack(False, message, message, outcome="blocked")

    # Step 2: validate arguments (order tools reject customer_id / user_id spoofing)
    if tool_name in APPROVED_ORDER_TOOLS:
        cleaned_args, validation_error = validate_order_tool_arguments(tool_name, tool_args)
        timeout_seconds = config.BACKEND_API_TIMEOUT_SECONDS
        timeout_message = "The order lookup timed out. Please try again."
        failure_message = "The order lookup failed to retrieve data."
        empty_message = "The order tool returned an empty response."
    else:
        cleaned_args, validation_error = validate_tool_arguments(tool_name, tool_args)
        timeout_seconds = config.MCP_TIMEOUT_SECONDS
        timeout_message = "The store catalog tool timed out. Please try again."
        failure_message = "The store catalog tool failed to retrieve live data."
        empty_message = "The store catalog tool returned an empty response."

    if validation_error is not None or cleaned_args is None:
        logger.warning("Rejected invalid tool arguments for %s: %s", tool_name, validation_error)
        message = f"Invalid arguments for {tool_name}: {validation_error}"
        _audit("invalid_args", False)
        return _pack(False, message, message, outcome="invalid_args")

    # Step 3: invoke the LangChain tool with a timeout capped by remaining chat deadline
    tool = tools_by_name[tool_name]
    try:
        raw_output = await asyncio.wait_for(
            tool.ainvoke(cleaned_args),
            timeout=clamp_timeout(timeout_seconds),
        )
    except TimeoutError:
        logger.warning("Tool '%s' timed out", tool_name)
        _audit("timeout", False, cleaned_args)
        return _pack(False, timeout_message, timeout_message, outcome="timeout")
    except Exception as error:
        logger.error("Tool '%s' failed: %s", tool_name, type(error).__name__)
        _audit("error", False, cleaned_args)
        return _pack(False, failure_message, failure_message, outcome="error")

    # Step 4: validate non-empty output and wrap as untrusted external data
    if tool_name in APPROVED_ORDER_TOOLS:
        from app.services.order_tools import minimize_order_payload_for_llm

        content = format_order_tool_result(tool_name, raw_output)
        raw_text = minimize_order_payload_for_llm(extract_tool_text(raw_output))
        if not raw_text:
            _audit("error", False, cleaned_args)
            return _pack(False, empty_message, empty_message, outcome="error")
        _audit("success", True, cleaned_args)
        return _pack(True, content, raw_text, outcome="success")

    raw_text = extract_tool_text(raw_output)
    if not raw_text:
        _audit("error", False, cleaned_args)
        return _pack(False, empty_message, empty_message, outcome="error")

    _audit("success", True, cleaned_args)
    return _pack(
        True,
        wrap_untrusted_tool_data(tool_name, raw_text),
        raw_text,
        outcome="success",
    )
