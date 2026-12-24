"""
Request / response shapes for the AI API.
Think of these as the JSON "forms" the API accepts and returns.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatHistoryMessage(BaseModel):
    # Why no "system": clients must not inject system instructions into history.
    # Why max_length=8000: same budget as the current user message; blocks huge history DoS.
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    # Reject client-supplied thread_id / user_id / other spoof fields (HTTP 422).
    model_config = ConfigDict(extra="forbid")

    # Why pattern=r"\S": a message with only spaces or newlines is rejected (422) before it reaches the model
    message: str = Field(min_length=1, max_length=8000, pattern=r"\S")
    conversation_id: str | None = None
    conversation_history: list[ChatHistoryMessage] | None = None


class ChatTokenMetrics(BaseModel):
    # Actual Ollama/LangChain usage only — null when metadata was missing
    prompt: int | None = None
    completion: int | None = None
    total: int | None = None
    source: str | None = None


class RagPathMetrics(BaseModel):
    # Counts and labels only — never chunk text or the customer question
    retrieval_strategy: str | None = None
    chunks_retrieved: int | None = None
    chunks_selected: int | None = None
    rerank_mode: str | None = None
    rerank_fallback: bool | None = None
    citation_status: str | None = None
    embedding_model: str | None = None
    index_status: str | None = None


class McpToolPathMetrics(BaseModel):
    name: str
    outcome: str


class McpPathMetrics(BaseModel):
    tools: list[McpToolPathMetrics] = Field(default_factory=list)


class AgentPathMetrics(BaseModel):
    plan_status: str | None = None
    execution_status: str | None = None
    task_count: int | None = None
    approval_required: bool | None = None


class ModelCallMetrics(BaseModel):
    # Phase 10 Unit 4C: role + configured model; never estimated tokens
    role: str
    model: str | None = None
    duration_ms: float | None = None


class ChatMetrics(BaseModel):
    # Privacy-safe operational metrics only (no prompts, answers, or tool payloads)
    correlation_id: str | None = None
    route: str | None = None
    # Phase 10 Unit 6B: prompt/model version ids only (never prompt text)
    prompt_version: str | None = None
    prompt_versions: dict[str, str] | None = None
    models: dict[str, str] | None = None
    stages_ms: dict[str, float] = Field(default_factory=dict)
    tokens: ChatTokenMetrics = Field(default_factory=ChatTokenMetrics)
    model_calls: int = 0
    tokens_complete: bool = False
    errors: list[str] = Field(default_factory=list)
    # Phase 10 Unit 4B: optional path counters (omit when the turn did not use that path)
    rag: RagPathMetrics | None = None
    mcp: McpPathMetrics | None = None
    agent: AgentPathMetrics | None = None
    # Phase 10 Unit 4C: optional per-call role/model list
    calls: list[ModelCallMetrics] | None = None


class ChatResponse(BaseModel):
    conversation_id: str
    user_message: str
    assistant_message: str
    model: str
    response_time: float
    # Advanced RAG Step 4: FAQ chunks that support the answer (empty for general/MCP-only turns)
    sources: list["KnowledgeSource"] = Field(default_factory=list)
    # True/False when this turn used FAQ retrieval; null for general or MCP-only turns
    found: bool | None = None
    # LangSmith root run id when tracing is on (Angular thumbs-up uses this); null otherwise
    langsmith_run_id: str | None = None
    # Phase 8 Unit 3: optional additive metrics (Angular may ignore)
    metrics: ChatMetrics | None = None
    # Phase 9 Unit 5: HITL pause (Angular/BFF may show Approve/Reject)
    awaiting_approval: bool | None = None
    approval_id: str | None = None
    approval_summary: str | None = None
    approval_expires_at: str | None = None
    approval_action_type: str | None = None
    approval_order_id: str | None = None


class ApprovalDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_id: str = Field(min_length=1, max_length=128, pattern=r"\S")
    approval_id: str = Field(min_length=1, max_length=64, pattern=r"\S")
    approved: bool
    reviewer_note: str | None = Field(default=None, max_length=500)


class ApprovalDecisionResponse(BaseModel):
    conversation_id: str
    approval_id: str
    approved: bool
    status: str
    assistant_message: str
    simulated: bool = True


class FeedbackRequest(BaseModel):
    # Root LangSmith run id returned on ChatResponse.langsmith_run_id
    run_id: str = Field(min_length=1, max_length=128, pattern=r"\S")
    # up = helpful (1.0), down = not helpful (0.0)
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=500)


class FeedbackResponse(BaseModel):
    accepted: bool
    key: str = "user_thumb"
    detail: str | None = None


class ModelRoleReadiness(BaseModel):
    configured_model: str
    status: Literal["ready", "missing", "unavailable"]


class ModelReadinessReport(BaseModel):
    chat: ModelRoleReadiness
    router: ModelRoleReadiness
    embedding: ModelRoleReadiness


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    ollama_status: Literal["connected", "unavailable"]
    model: str
    # Additive. The status pill still reads status, ollama_status, and model.
    model_readiness: ModelReadinessReport


class OllamaModelInfo(BaseModel):
    name: str
    size: int | None = None
    modified_at: str | None = None


class ModelsResponse(BaseModel):
    models: list[OllamaModelInfo]
    configured_model: str


class ErrorResponse(BaseModel):
    detail: str


# --- RAG (Phase E): knowledge base endpoints ---

class AskRequest(BaseModel):
    # Why max_length: a long question is more text for the model to read, and no FAQ question is that long
    question: str = Field(min_length=1, max_length=500, pattern=r"\S")


class KnowledgeSource(BaseModel):
    # One matched FAQ chunk: where it came from, how close it was, and a short excerpt
    source: str
    source_path: str
    document_type: str
    chunk_index: int
    score: float
    excerpt: str
    # Optional Advanced RAG fields (safe for older clients to ignore)
    citation_index: int | None = None
    chunk_id: str | None = None


class AskResponse(BaseModel):
    # found=True: the answer is built from the sources listed here
    # found=False: the knowledge base does not answer it, and sources is empty
    answer: str
    found: bool
    sources: list[KnowledgeSource]


class KnowledgeDocument(BaseModel):
    source: str
    source_path: str
    document_type: str
    ingested_at: str
    chunk_count: int


class KnowledgeDocumentsResponse(BaseModel):
    documents: list[KnowledgeDocument]


class KnowledgeStatusResponse(BaseModel):
    chroma_status: Literal["ok", "needs_reindex", "unavailable"]
    collection: str
    document_count: int
    chunk_count: int
    embedding_status: Literal["ready", "model_missing", "unavailable"]


class FileProblem(BaseModel):
    source_path: str
    reason: str


class DuplicateFile(BaseModel):
    source_path: str
    same_as: str


class IngestReportResponse(BaseModel):
    added: list[str]
    updated: list[str]
    unchanged: list[str]
    errors: list[FileProblem]
    duplicates: list[DuplicateFile]
    stale: list[str]


class DeleteDocumentResponse(BaseModel):
    source_path: str
    chunks_deleted: int
