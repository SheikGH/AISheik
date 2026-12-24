"""
Optional live chat latency sampler (deferred Phase 8 measurement).

Collects a sized sample of BFF chat round-trips and writes p50/p95 (and mean)
only when sample size is large enough. Does not invent percentiles from one smoke.

Run from ai-service/ (requires ASP.NET :5006 + AI :8001 + Ollama):

  python -m scripts.sample_chat_latency --samples 12
  python -m scripts.sample_chat_latency --samples 20 --message "Hello"

Credentials default to Development seed user (override via env):
  SAMPLE_CHAT_EMAIL / SAMPLE_CHAT_PASSWORD
  SAMPLE_CHAT_BFF_BASE (default http://localhost:5006)
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"
MIN_SAMPLES_FOR_P95 = 10


def percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        raise ValueError("empty sample")
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    weight = rank - low
    return sorted_values[low] * (1 - weight) + sorted_values[high] * weight


def login(client: httpx.Client, base: str, email: str, password: str) -> str:
    response = client.post(
        f"{base}/api/auth/login",
        json={"email": email, "password": password},
        timeout=30.0,
    )
    response.raise_for_status()
    payload = response.json()
    token = payload.get("token") or payload.get("accessToken") or payload.get("access_token")
    if not token:
        raise RuntimeError(f"Login response missing token keys: {list(payload.keys())}")
    return str(token)


def one_chat(
    client: httpx.Client,
    *,
    base: str,
    token: str,
    message: str,
    conversation_id: str,
) -> dict[str, Any]:
    correlation = str(uuid.uuid4())
    started = time.perf_counter()
    response = client.post(
        f"{base}/api/ai/chat",
        headers={
            "Authorization": f"Bearer {token}",
            "X-Correlation-Id": correlation,
            "Content-Type": "application/json",
        },
        json={"message": message, "conversation_id": conversation_id},
        timeout=120.0,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    body: dict[str, Any] = {}
    try:
        body = response.json()
    except Exception:
        body = {}
    metrics = body.get("metrics") if isinstance(body, dict) else None
    return {
        "status_code": response.status_code,
        "client_elapsed_ms": round(elapsed_ms, 3),
        "correlation_id": correlation,
        "has_metrics": isinstance(metrics, dict),
        "response_time_s": body.get("response_time") if isinstance(body, dict) else None,
        "route": (metrics or {}).get("route") if isinstance(metrics, dict) else None,
        "stages_ms": (metrics or {}).get("stages_ms") if isinstance(metrics, dict) else None,
        "tokens_total": ((metrics or {}).get("tokens") or {}).get("total")
        if isinstance(metrics, dict)
        else None,
    }


def summarize(samples: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [row for row in samples if row.get("status_code") == 200]
    latencies = sorted(float(row["client_elapsed_ms"]) for row in ok)
    summary: dict[str, Any] = {
        "requested_samples": len(samples),
        "successful_samples": len(ok),
        "failed_samples": len(samples) - len(ok),
        "min_samples_for_p95": MIN_SAMPLES_FOR_P95,
    }
    if not latencies:
        summary["percentiles_published"] = False
        summary["reason"] = "No successful samples"
        return summary

    summary["mean_ms"] = round(statistics.mean(latencies), 3)
    summary["min_ms"] = round(latencies[0], 3)
    summary["max_ms"] = round(latencies[-1], 3)
    summary["p50_ms"] = round(percentile(latencies, 50), 3)

    if len(latencies) >= MIN_SAMPLES_FOR_P95:
        summary["p95_ms"] = round(percentile(latencies, 95), 3)
        summary["percentiles_published"] = True
    else:
        summary["p95_ms"] = None
        summary["percentiles_published"] = False
        summary["reason"] = (
            f"Need at least {MIN_SAMPLES_FOR_P95} successful samples for p95 "
            f"(got {len(latencies)}); p50 still recorded for inspection."
        )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Sample BFF chat latency and compute p50/p95")
    parser.add_argument("--samples", type=int, default=12, help="number of chat calls (default 12)")
    parser.add_argument("--message", default="Hello", help="chat message text")
    parser.add_argument(
        "--base",
        default=os.getenv("SAMPLE_CHAT_BFF_BASE", "http://localhost:5006"),
        help="ASP.NET BFF base URL",
    )
    parser.add_argument(
        "--email",
        default=os.getenv("SAMPLE_CHAT_EMAIL", "user@ecommerce.ai"),
        help="login email",
    )
    parser.add_argument(
        "--password",
        default=os.getenv("SAMPLE_CHAT_PASSWORD", "User123!"),
        help="login password",
    )
    parser.add_argument(
        "--out",
        default="",
        help="optional output JSON path (default docs/phase8-deferred-latency-*.json)",
    )
    args = parser.parse_args()

    if args.samples < 1:
        raise SystemExit("--samples must be >= 1")

    conversation_id = f"latency-{uuid.uuid4().hex[:12]}"
    samples: list[dict[str, Any]] = []

    with httpx.Client() as client:
        token = login(client, args.base.rstrip("/"), args.email, args.password)
        for index in range(args.samples):
            row = one_chat(
                client,
                base=args.base.rstrip("/"),
                token=token,
                message=args.message,
                conversation_id=conversation_id,
            )
            row["index"] = index
            samples.append(row)
            print(
                f"[{index + 1}/{args.samples}] status={row['status_code']} "
                f"elapsed_ms={row['client_elapsed_ms']} route={row.get('route')}"
            )
            # Stay under default ai-chat rate limit (10/user/minute) with headroom
            if index + 1 < args.samples:
                time.sleep(6.5)

    report = {
        "report_type": "phase8_deferred_latency_sample",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "bff_base": args.base.rstrip("/"),
        "message": args.message,
        "conversation_id": conversation_id,
        "summary": summarize(samples),
        "samples": samples,
        "notes": [
            "Client elapsed includes BFF + AI + model time.",
            "p95 is published only when successful_samples >= 10.",
            "Do not treat a single smoke as a percentile baseline.",
        ],
    }

    out_path = Path(args.out) if args.out else (
        DOCS_DIR / f"phase8-deferred-latency-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"Wrote {out_path}")
    return 0 if report["summary"]["successful_samples"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
