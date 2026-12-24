"""
LangGraph workflow package for the E-Commerce AI service.

Modules:
  - state.py         -> TypedDict workflow state, routing schema, and turn-state builder
  - plan_schema.py   -> Phase 9 AgentPlan / AgentTask / ToolArgsDecision schemas
  - plan_validator.py-> Deterministic plan validation (no tool execution)
  - planner.py       -> Business-goal detection + structured planning node helpers
  - agent_executor.py-> Phase 9 Unit 3 plan-constrained tool selection + execution
  - workflow_orchestrator.py -> Phase 9 Unit 4 ready-queue workflow orchestration
  - approval.py      -> Phase 9 Unit 5 HITL prepare/interrupt/simulate (no live writes)
  - mcp_subgraph.py  -> Guarded MCP tools executed through LangGraph ToolNode
  - nodes.py         -> Reusable node functions and conditional-edge helpers
  - checkpointer.py  -> memory/sqlite/postgres saver factory and FastAPI lifespan helpers
  - workflow.py      -> Compiled StateGraph builder, ownership gate, and execution entrypoint
  - hitl_demo.py     -> Standalone Human-in-the-Loop sample workflow (interrupt + Command)
"""
