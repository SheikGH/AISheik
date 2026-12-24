"""
Baseline report metadata helpers (Phase 8 Unit 1).

Live and offline baseline reports must record:
  - evaluation date (UTC)
  - model names
  - prompt versions
  - dataset versions
  - retrieval configuration

This module reads versions from MANIFEST.json and live knobs from app.config
without changing application behaviour.
"""

# Cell 1: imports
import json
from datetime import datetime, timezone
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = EVALS_DIR / "datasets" / "MANIFEST.json"
BASELINES_DIR = EVALS_DIR / "baselines"


# Cell 2: load the dataset/prompt version registry
def load_manifest() -> dict:
    # Step 1: require MANIFEST.json so baseline reports stay reproducible
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {MANIFEST_PATH}")

    # Step 2: parse JSON
    with MANIFEST_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


# Cell 3: dataset_version map for the datasets used in a report
def dataset_versions_for(dataset_names: list[str], manifest: dict | None = None) -> dict[str, str]:
    # Step 1: load manifest when the caller did not pass one
    data = manifest or load_manifest()
    datasets = data.get("datasets") or {}

    # Step 2: collect versions (missing names stay explicit)
    versions: dict[str, str] = {}
    for name in dataset_names:
        entry = datasets.get(name) or {}
        versions[name] = str(entry.get("version") or "unknown")
    return versions


# Cell 4: prompt version pointers from the manifest
def prompt_versions(manifest: dict | None = None) -> dict[str, str]:
    data = manifest or load_manifest()
    return dict(data.get("prompt_versions") or {})


# Cell 5: retrieval knobs currently configured in the AI service
# Why import app.config: baseline reports must mirror the real runtime settings.
def retrieval_configuration() -> dict:
    from app import config

    return {
        "RETRIEVAL_TOP_K": config.RETRIEVAL_TOP_K,
        "RETRIEVAL_MIN_SCORE": config.RETRIEVAL_MIN_SCORE,
        "HYBRID_RETRIEVAL_ENABLED": config.HYBRID_RETRIEVAL_ENABLED,
        "QUERY_REWRITE_ENABLED": config.QUERY_REWRITE_ENABLED,
        "RERANK_ENABLED": config.RERANK_ENABLED,
        "RERANK_MODE": config.RERANK_MODE,
        "RETRIEVAL_CANDIDATE_POOL": config.RETRIEVAL_CANDIDATE_POOL,
        "BM25_CANDIDATE_POOL": config.BM25_CANDIDATE_POOL,
        "RRF_K": config.RRF_K,
        "CHUNK_SIZE": config.CHUNK_SIZE,
        "CHUNK_OVERLAP": config.CHUNK_OVERLAP,
        "CHROMA_COLLECTION_NAME": config.CHROMA_COLLECTION_NAME,
        "EMBEDDING_MODEL": config.EMBEDDING_MODEL,
    }


# Cell 6: model identifiers (chat / router / embedding)
def model_configuration(*, used: bool = True) -> dict:
    # Step 1: when a fixtures-only wiring run never called Ollama, mark models unused
    if not used:
        return {
            "chat": "n/a (fixtures)",
            "router": "n/a (fixtures)",
            "embedding": "n/a (fixtures)",
        }

    # Step 2: read the live config values
    from app import config

    return {
        "chat": config.OLLAMA_MODEL,
        "router": config.LANGGRAPH_ROUTER_MODEL,
        "embedding": config.EMBEDDING_MODEL,
    }


# Cell 7: average scores while excluding skipped evaluator rows
def average_excluding_skipped(rows: list[dict], key: str) -> float | None:
    values = [
        row["score"]
        for row in rows
        if row.get("key") == key
        and row.get("score") is not None
        and not (row.get("metadata") or {}).get("skipped")
    ]
    if not values:
        return None
    return sum(values) / len(values)


# Cell 8: count skipped metric rows in a suite report
def skipped_metric_count(rows: list[dict]) -> int:
    return sum(1 for row in rows if (row.get("metadata") or {}).get("skipped"))


# Cell 9: build the shared baseline envelope required for offline and live reports
def build_baseline_envelope(
    *,
    mode: str,
    baseline_kind: str,
    dataset_names: list[str],
    suites: list[dict],
    models_used: bool,
    notes: list[str] | None = None,
) -> dict:
    # Step 1: load versions once
    manifest = load_manifest()

    # Step 2: UTC timestamp so live and offline runs are comparable
    evaluation_date_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    # Step 3: assemble the required metadata block
    return {
        "report_type": "phase8_unit1_baseline",
        "evaluation_date_utc": evaluation_date_utc,
        "mode": mode,
        "baseline_kind": baseline_kind,
        "dataset_versions": dataset_versions_for(dataset_names, manifest),
        "models": model_configuration(used=models_used),
        "prompt_versions": prompt_versions(manifest),
        "retrieval_configuration": retrieval_configuration(),
        "suites": suites,
        "notes": notes
        or [
            "Heuristic scores only; not ground truth.",
            "Fixture/wiring baselines are not product-quality claims.",
            "Synthetic FAQ/catalog/order fixtures only — no real customer data.",
        ],
        "manifest_version": manifest.get("manifest_version"),
        "phase": manifest.get("phase"),
    }


# Cell 10: write JSON + Markdown baseline artifacts
def save_baseline_report(report: dict, *, kind: str) -> tuple[Path, Path]:
    # Step 1: choose offline/ or live/ under evals/baselines/
    folder_name = "live" if kind == "live" else "offline"
    target_dir = BASELINES_DIR / folder_name
    target_dir.mkdir(parents=True, exist_ok=True)

    # Step 2: stable file stem from the evaluation timestamp
    stamp = (
        str(report.get("evaluation_date_utc") or "unknown")
        .replace(":", "")
        .replace("+00:00", "Z")
    )
    json_path = target_dir / f"baseline_{stamp}.json"
    md_path = target_dir / f"baseline_{stamp}.md"

    # Step 3: write JSON
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    # Step 4: write a short Markdown summary
    md_path.write_text(render_baseline_markdown(report), encoding="utf-8")
    return json_path, md_path


# Cell 11: Markdown rendering for humans
def render_baseline_markdown(report: dict) -> str:
    kind = report.get("baseline_kind") or "wiring"
    banner = (
        "> **Wiring baseline** — fixture/rules scores validate evaluators and datasets. "
        "Do not treat these averages as live model quality."
        if kind == "wiring"
        else "> **Quality baseline** — live predictions against labelled datasets. "
        "Heuristic only; human review still required for flagged rows."
    )

    lines = [
        "# Phase 8 – Evaluation baseline",
        "",
        banner,
        "",
        f"- Evaluation date (UTC): `{report.get('evaluation_date_utc')}`",
        f"- Mode: `{report.get('mode')}`",
        f"- Baseline kind: `{kind}`",
        "",
        "## Models",
        "",
    ]
    for key, value in (report.get("models") or {}).items():
        lines.append(f"- `{key}`: `{value}`")

    lines.extend(["", "## Dataset versions", ""])
    for key, value in (report.get("dataset_versions") or {}).items():
        lines.append(f"- `{key}`: `{value}`")

    lines.extend(["", "## Prompt versions", ""])
    for key, value in (report.get("prompt_versions") or {}).items():
        lines.append(f"- `{key}`: `{value}`")

    lines.extend(["", "## Retrieval configuration", "", "| Setting | Value |", "|---|---|"])
    for key, value in (report.get("retrieval_configuration") or {}).items():
        lines.append(f"| `{key}` | `{value}` |")

    lines.extend(
        [
            "",
            "## Suites",
            "",
            "| Suite | Mode | Examples | Skipped metrics | Key averages |",
            "|---|---|---|---|---|",
        ]
    )
    for suite in report.get("suites") or []:
        averages = suite.get("averages") or {}
        # Show up to three average keys so the table stays readable
        preview_parts = []
        for metric_key, metric_value in list(averages.items())[:3]:
            cell = "n/a" if metric_value is None else f"{metric_value:.3f}"
            preview_parts.append(f"{metric_key}={cell}")
        preview = "; ".join(preview_parts) if preview_parts else "n/a"
        lines.append(
            "| `{suite}` | `{mode}` | `{count}` | `{skipped}` | {preview} |".format(
                suite=suite.get("suite"),
                mode=suite.get("mode"),
                count=suite.get("example_count"),
                skipped=suite.get("skipped_metric_count", 0),
                preview=preview,
            )
        )

    lines.extend(["", "## Human review", ""])
    any_review = False
    for suite in report.get("suites") or []:
        for item in suite.get("human_review_questions") or []:
            any_review = True
            lines.append(f"- `{suite.get('suite')}`: `{item}`")
    if not any_review:
        lines.append("- none flagged")

    lines.extend(["", "## Notes", ""])
    for note in report.get("notes") or []:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)
