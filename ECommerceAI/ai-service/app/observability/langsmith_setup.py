"""
LangSmith configuration helpers (Phase B + Phase 6 privacy).

Plain functions only:
  1) Decide whether tracing should be on
  2) Align process env with that decision (without logging secrets)
  3) Build safe run metadata / LangChain config for later phases
  4) Install a privacy-aware Client anonymizer when tracing is enabled

The chatbot must keep working when LangSmith is disabled, misconfigured, or unreachable.
"""

# Cell 1: imports
import logging
import os

from app import config
from app.governance.prompt_versions import governance_trace_metadata
from app.observability.trace_redaction import redact_trace_payload

logger = logging.getLogger(__name__)

# Cell 2: field names that must never appear in uploaded metadata
_SENSITIVE_METADATA_KEYS = {
    "api_key",
    "apikey",
    "authorization",
    "password",
    "secret",
    "token",
    "access_token",
    "refresh_token",
    "admin_api_key",
    "x-admin-key",
    "langsmith_api_key",
    "internal_ai_jwt_key",
    "internal_ai_jwt",
    "jwt",
    "bearer",
    "cookie",
    "credential",
    "credentials",
    "email",
    "full_name",
    "phone",
}


# Cell 3: read whether the operator asked for tracing
def wants_tracing() -> bool:
    # Step 1: use the boolean already parsed in config.py
    return bool(config.LANGSMITH_TRACING)


# Cell 4: read whether an API key is present (never log the value)
def has_api_key() -> bool:
    # Step 1: empty string means "no key"
    return bool(config.LANGSMITH_API_KEY)


# Cell 5: tracing is only truly enabled when the flag and the key are both set
# Example output: False when LANGSMITH_TRACING=true but LANGSMITH_API_KEY is blank
def is_tracing_enabled() -> bool:
    # Step 1: both conditions must be true
    return wants_tracing() and has_api_key()


# Cell 6: remove secret-looking keys from a metadata dict before tracing
# Example: {"conversation_id": "c-1", "api_key": "x"} -> {"conversation_id": "c-1"}
def safe_metadata(values: dict | None = None) -> dict:
    # Step 1: start from an empty dict when nothing was passed
    source = values or {}

    # Step 2: copy only non-sensitive keys
    cleaned: dict = {}
    for key, value in source.items():
        key_text = str(key).strip().lower().replace(" ", "_")
        if key_text in _SENSITIVE_METADATA_KEYS:
            continue
        if "api_key" in key_text or key_text.endswith("_token") or key_text.endswith("_secret"):
            continue
        cleaned[key] = value

    # Step 3: return the safe copy
    return cleaned


# Cell 7: build a LangChain / LangGraph runnable config with conversation metadata
# Example output keys: configurable.thread_id, run_name, tags, metadata
def build_run_config(
    conversation_id: str,
    route: str | None = None,
    tags: list[str] | None = None,
    run_name: str = "ecommerce_chat",
    extra_metadata: dict | None = None,
    thread_id: str | None = None,
) -> dict:
    # Step 1: start with a stable project tag list
    tag_list = ["ecommerceai"]
    if tags:
        tag_list.extend(tags)
    if route:
        tag_list.append(f"route:{route}")

    # Step 2: keep conversation identity in metadata (not as a secret)
    # Why separate thread_id: LangGraph checkpoints use the owned thread; Angular only sees conversation_id.
    checkpoint_thread_id = thread_id or conversation_id
    # Unit 6B: prompt/model version ids travel with every run (never prompt text).
    metadata = safe_metadata(
        {
            "conversation_id": conversation_id,
            "service": "ai-service",
            "ollama_model": config.OLLAMA_MODEL,
            "router_model": config.LANGGRAPH_ROUTER_MODEL,
            **governance_trace_metadata(route=route),
        }
    )
    if extra_metadata:
        metadata.update(safe_metadata(extra_metadata))

    # Step 3: return the config shape LangChain/LangGraph expect
    return {
        "configurable": {"thread_id": checkpoint_thread_id},
        "run_name": run_name,
        "tags": tag_list,
        "metadata": metadata,
    }


# Cell 7b: convenience builder for LangChain chain / model ainvoke calls (Phase C)
# Why a separate helper: chat, RAG, and router each want a clear run_name and tags
# Example: build_langchain_config(run_name="langchain_general_chat", tags=["langchain"])
def build_langchain_config(
    *,
    run_name: str,
    conversation_id: str | None = None,
    route: str | None = None,
    tags: list[str] | None = None,
    extra_metadata: dict | None = None,
) -> dict:
    # Step 1: standalone LangChain calls (knowledge ask, unit tests) may have no conversation id
    thread_id = (conversation_id or "").strip() or "langchain-standalone"

    # Step 2: always include the langchain tag so traces are easy to filter in LangSmith
    tag_list = ["langchain"]
    if tags:
        tag_list.extend(tags)

    # Step 3: reuse the shared run-config shape
    return build_run_config(
        conversation_id=thread_id,
        route=route,
        tags=tag_list,
        run_name=run_name,
        extra_metadata=extra_metadata,
    )


# Cell 7c: root config for one LangGraph chat turn (Phase D)
# Why a dedicated helper: the compiled graph ainvoke should be the single root run.
# Example: build_graph_run_config("conv-1")["run_name"] == "ecommerce_chat_graph"
def build_graph_run_config(
    conversation_id: str,
    *,
    tags: list[str] | None = None,
    extra_metadata: dict | None = None,
    thread_id: str | None = None,
) -> dict:
    # Step 1: keep langgraph + chat tags so the LangSmith UI can filter workflow traces
    tag_list = ["langgraph", "chat"]
    if tags:
        tag_list.extend(tags)

    # Step 2: build the root run config (owned thread_id for checkpoints when provided)
    return build_run_config(
        conversation_id=conversation_id,
        tags=tag_list,
        run_name="ecommerce_chat_graph",
        extra_metadata=extra_metadata,
        thread_id=thread_id,
    )


# Cell 7d: keep only safe tracing fields from a LangGraph-injected RunnableConfig
# Why: LangGraph's node `config` also contains large runtime objects we must not copy into child runs.
# Example output: {"callbacks": <manager>, "metadata": {"conversation_id": "c-1"}}
def extract_parent_trace_config(runnable_config: dict | None = None) -> dict | None:
    # Step 1: nothing to extract
    if not runnable_config:
        return None

    # Step 2: copy callbacks when present (this is what nests child spans under the graph root)
    parent: dict = {}
    if runnable_config.get("callbacks") is not None:
        parent["callbacks"] = runnable_config["callbacks"]

    # Step 3: keep only a small safe metadata subset
    metadata = runnable_config.get("metadata") or {}
    # Why user_id is allowed: observability/audit only — never email/name/tokens; not used for authz
    safe = safe_metadata(
        {
            "conversation_id": metadata.get("conversation_id"),
            "correlation_id": metadata.get("correlation_id"),
            "user_id": metadata.get("user_id"),
            "service": metadata.get("service"),
            "ollama_model": metadata.get("ollama_model"),
            "router_model": metadata.get("router_model"),
        }
    )
    safe = {key: value for key, value in safe.items() if value is not None}
    if safe:
        parent["metadata"] = safe

    # Step 4: return None when there was nothing useful
    return parent or None


# Cell 7e: copy parent callbacks onto a child run config so nested spans stay under one tree
# Why: child LangChain/MCP calls should inherit the graph tracer callbacks when present.
def attach_parent_callbacks(child_config: dict, parent_config: dict | None = None) -> dict:
    # Step 1: start from a shallow copy so callers keep their original dict
    merged = dict(child_config or {})

    # Step 2: nothing to attach when there is no parent
    if not parent_config:
        return merged

    # Step 3: reuse the parent callback manager when LangGraph provided one
    parent_callbacks = parent_config.get("callbacks")
    if parent_callbacks is not None:
        merged["callbacks"] = parent_callbacks

    # Step 4: fill missing metadata keys from the parent (do not overwrite child values)
    parent_metadata = parent_config.get("metadata") or {}
    child_metadata = dict(merged.get("metadata") or {})
    for key, value in parent_metadata.items():
        child_metadata.setdefault(key, value)
    merged["metadata"] = safe_metadata(child_metadata)

    # Step 5: return the nested-friendly config
    return merged


# Cell 8: sync process env for the LangSmith SDK, without ever printing the API key
def _apply_sdk_env(enabled: bool) -> None:
    # Step 1: turn the SDK flag on or off
    os.environ["LANGSMITH_TRACING"] = "true" if enabled else "false"

    # Step 2: project name always mirrors config (safe to expose)
    os.environ["LANGSMITH_PROJECT"] = config.LANGSMITH_PROJECT

    # Step 3: optional endpoint / workspace — set only when configured
    if config.LANGSMITH_ENDPOINT:
        os.environ["LANGSMITH_ENDPOINT"] = config.LANGSMITH_ENDPOINT
    if config.LANGSMITH_WORKSPACE_ID:
        os.environ["LANGSMITH_WORKSPACE_ID"] = config.LANGSMITH_WORKSPACE_ID

    # Step 4: API key — set only when tracing is enabled; never log it
    if enabled and config.LANGSMITH_API_KEY:
        os.environ["LANGSMITH_API_KEY"] = config.LANGSMITH_API_KEY


# Cell 8b: build a Client that redacts inputs / outputs / metadata / errors before upload
def build_privacy_aware_client():
    """
    LangSmith Client with anonymizer=redact_trace_payload (Phase 6).
    Call only after env vars are set. Never log the API key.
    """
    from langsmith import Client

    kwargs: dict = {"anonymizer": redact_trace_payload}
    if config.LANGSMITH_ENDPOINT:
        kwargs["api_url"] = config.LANGSMITH_ENDPOINT
    if config.LANGSMITH_WORKSPACE_ID:
        kwargs["workspace_id"] = config.LANGSMITH_WORKSPACE_ID
    # api_key is picked up from LANGSMITH_API_KEY env set by _apply_sdk_env
    return Client(**kwargs)


# Cell 8c: install or clear the global LangSmith client used by auto-tracing
def _install_global_client(*, enabled: bool) -> None:
    try:
        from langsmith import configure
    except Exception:
        logger.warning("LangSmith configure() unavailable; continuing without global client hooks")
        return

    try:
        if enabled:
            configure(
                client=build_privacy_aware_client(),
                enabled=True,
                project_name=config.LANGSMITH_PROJECT,
            )
        else:
            configure(client=None, enabled=False)
    except Exception:
        # Tracing must never break chat startup
        logger.exception("Failed to install LangSmith privacy client; chat continues")


# Cell 9: call once at startup (and in tests) to configure or safely disable tracing
def configure_langsmith() -> bool:
    # Step 1: operator left tracing off — keep SDK quiet
    if not wants_tracing():
        _apply_sdk_env(enabled=False)
        _install_global_client(enabled=False)
        logger.info("LangSmith tracing disabled | project=%s", config.LANGSMITH_PROJECT)
        return False

    # Step 2: tracing requested but no key — warn and force SDK off so chat still works
    if not has_api_key():
        _apply_sdk_env(enabled=False)
        _install_global_client(enabled=False)
        logger.warning(
            "LangSmith tracing requested but LANGSMITH_API_KEY is empty; "
            "tracing stays off and the chatbot continues normally | project=%s",
            config.LANGSMITH_PROJECT,
        )
        return False

    # Step 3: flag + key present — enable SDK env + privacy-aware Client (still do not log the key)
    _apply_sdk_env(enabled=True)
    _install_global_client(enabled=True)
    logger.info(
        "LangSmith tracing enabled | project=%s | endpoint_set=%s | privacy_redaction=on",
        config.LANGSMITH_PROJECT,
        bool(config.LANGSMITH_ENDPOINT),
    )
    return True
