# AGENTS.md — Engineering Guidelines for PayAssist

This file defines the working rules and conventions for contributors and AI coding assistants working in this repository.

## Project Context
- **PayAssist** is a modular, Python-based AI payment support assistant built as a learning project.
- The user wants to **understand every piece of code**, not blindly generate a large codebase.
- Build incrementally by milestone. Explain design choices, Python concepts, and SQL concepts clearly.

## Core Architecture Principles
1. **Deterministic logic is the source of truth.** Never let an LLM invent balances, transaction statuses, or refund calculations.
2. **Keep layers separated.** Interface (CLI / future Streamlit or API), assistant orchestration, tools/business logic, policy lookup (RAG), and database access belong in separate modules.
3. **Minimal dependencies.** Prefer Python's standard library (e.g., `sqlite3`, `pathlib`, `json`) before adding third-party packages. Do not install heavy frameworks without explicit discussion.
4. **Money handling.** Always store and calculate currency amounts as **integer minor units** (e.g., cents: `4999` for `$49.99`), never floating-point numbers.

## Security & Safety Rules
- Never commit secrets, API keys, or local databases (`.env`, `*.db`).
- Always use parameterized SQL queries (`?` placeholders), never string interpolation or f-strings.
- Scope all customer queries to the active `customer_id`.
- Require explicit confirmation before any state-changing action (e.g., creating a refund request or escalating a dispute).

## Code Style & Testing Conventions
- Use clear type hints on function signatures.
- Keep functions small, single-purpose, and easy to read.
- Raise explicit exceptions or return typed results rather than failing silently.
- Add focused `pytest` unit tests for business rules and database functions as each milestone is built.
- Do not add speculative files or implement future milestones unless requested.
