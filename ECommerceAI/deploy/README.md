# Local HTTPS stack

Windows opens only `https://localhost:8443`. SQL Server and Ollama stay on Windows. The browser, the API, and the AI service start with:

```text
docker compose --env-file deploy/env/staging.env -f deploy/compose.yaml up -d
```

Compose starts `ai`, then `api`, then `web`. The one-shot migrate, admin, and ingest jobs stay out of this command. The container environment comes from `ECOMMERCE_ENVIRONMENT` in the env file. A Windows `ASPNETCORE_ENVIRONMENT=Development` value is not copied into the container.

Stop with:

```text
docker compose --env-file deploy/env/staging.env -f deploy/compose.yaml stop
```

`stop` sends SIGTERM. The AI process closes the SQLite checkpoint file before it exits. Start again with the same `up -d` command. The Chroma and checkpoint volumes remain. `docker compose down -v` deletes those volumes.

Retention and config rollback (Phase 10 Unit 6D): no auto-TTL purge — operator resets only. Playbook: [`../ai-service/docs/phase10-unit6-ai-governance.md`](../ai-service/docs/phase10-unit6-ai-governance.md).

## Trust the Caddy certificate

Caddy uses `tls internal`. The root certificate is stored in the `caddy` volume at `/data/caddy/pki/authorities/local/root.crt`. The private key stays in that volume.

After `web` has started once:

```text
docker compose --env-file deploy/env/staging.env -f deploy/compose.yaml cp web:/data/caddy/pki/authorities/local/root.crt $env:TEMP\ecommerce-caddy-root.crt
certutil -user -addstore Root $env:TEMP\ecommerce-caddy-root.crt
```

`certutil` adds the root to the current user's trusted store. Edge and Chrome then open `https://localhost:8443` without a certificate warning. Windows `curl` still refuses the certificate until revocation checking is skipped (`curl --ssl-no-revoke`), because this local authority publishes no revocation list. The chain itself is trusted.

If the Caddy volume is removed, Caddy creates a new root. Export and import that new root. Remove the old one from `Cert:\CurrentUser\Root` when its subject is the previous Caddy local authority.

A later LAN address needs a new certificate name, a wider port binding, and the same kind of trust step. This stack stays on `127.0.0.1:8443`.

## Resource limits (Phase 10 Unit 5A)

Rate limits, chat deadlines, MCP concurrency, and message/RAG size caps are different controls. The beginner map is in [`../ai-service/docs/phase10-unit5-cost-resource-limits.md`](../ai-service/docs/phase10-unit5-cost-resource-limits.md). Commented optional override names are listed in `deploy/env/staging.env.example`.

## Verification & operator runbook (Phase 10 Unit 7)

Offline vs optional live vs not claimed, plus Windows/Docker re-verify steps: [`../ai-service/docs/phase10-unit7-production-verification.md`](../ai-service/docs/phase10-unit7-production-verification.md) (§4 runbook). Mocked or Staging smoke alone does not certify production readiness.
