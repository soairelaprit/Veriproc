# ADR-0001: Record architecture decisions

- **Status:** Accepted
- **Date:** 2026-09-26
- **Deciders:** Veriproc team

## Context

Veriproc is a computer vision project. Choices about models, datasets,
training setup, and deployment have long-lasting effects, and the reasoning
behind them is easily lost once the people involved move on or forget.

## Decision

We record significant decisions as Architecture Decision Records in
`docs/adr/`, using `docs/adr/template.md`. Files are numbered sequentially
(`NNNN-short-title.md`) and are immutable once accepted; changes are made by
superseding them with a new ADR.

Ongoing project context (setup, commands, conventions, gotchas) lives in
`AGENTS.md` at the repo root.

## Alternatives considered

- **No written record** — zero overhead, but the rationale is lost.
- **Wiki / external docs** — drifts from the code and isn't versioned with it.

## Consequences

- Decisions are reviewable in pull requests alongside the code they affect.
- New contributors and AI agents can understand the "why" from the repo alone.
- Small ongoing cost of writing an ADR for each significant decision.
