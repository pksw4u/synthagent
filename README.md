# SynthAgent

An autonomous meta-agent system that dynamically generates prompts, tool plans, and strategies for any given task. Uses NVIDIA NIM for LLM inference and Tavily for web search.

## Architecture

```
                       ┌──────────────────────────┐
TASK (free-form)  ───► │  META-PROMPT GENERATOR   │
+ success criteria     │  (MPG)                   │
                       └────────────┬─────────────┘
                                    │ synthesizes
                                    ▼
                       ┌──────────────────────────┐
                       │  TASK PROMPT P           │
                       │  + TOOL PLAN T           │
                       │  + STRATEGY S            │
                       └────────────┬─────────────┘
                                    │ runs inside
                                    ▼
    ┌──────────────────────────────────────────────────────────────┐
    │                   SYNTHAGENT (the loop)                   │
    │                                                              │
    │    ┌─────────┐    plan     ┌─────────┐   tool calls   ┌─────┐│
    │    │ PLANNER │ ──────────► │EXECUTOR │ ─────────────► │ENV  ││
    │    └────┬────┘             └────┬────┘                └──┬──┘│
    │         ▲                       │ observations           │   │
    │         │ replan                ▼                        │   │
    │         │                 ┌─────────┐                    │   │
    │         └──────────────── │MEMORY / │ ◄──────────────────┘   │
    │                           │STATE S  │                        │
    │                           └────┬────┘                        │
    │                                │ trajectory                  │
    │                                ▼                             │
    │                         ┌─────────────┐                      │
    │                         │  VERIFIER V │                      │
    │                         └──────┬──────┘                      │
    │                                │ score + critique            │
    │                                ▼                             │
    │                         ┌─────────────┐                      │
    │                         │ REFLECTOR R │ ──► revise P/T/S     │
    │                         └─────────────┘                      │
    └──────────────────────────────────────────────────────────────┘
                                    │
                     loop until V=Pass or budget exhausted
```

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

On first run, the onboarding wizard prompts for API keys and saves them to `.env`.

**Dependencies:** only `requests` (no heavy framework required).

**Model:** configurable via `NVIDIA_MODEL` in `.env` — defaults to `meta/llama-3.1-70b-instruct`.

## File Map

| File | Purpose |
|------|---------|
| `main.py` | CLI entry point with onboarding wizard |
| `config.py` | Environment loader and project paths |
| `llm.py` | NVIDIA NIM client with retry logic |
| `tools.py` | Agent tools: web search, file I/O, code execution |
| `memory.py` | Persistent trajectory and lesson storage |
| `mpg.py` | Meta-Prompt Generator (synthesizes P/T/S) |
| `verifier.py` | LLM-as-judge evaluation against criteria |
| `reflector.py` | Failure diagnosis and P/T/S revision |
| `harness.py` | PEV loop coordinator |

## Security Notes

- File I/O tools are restricted to the project directory
- Python execution runs in a subprocess with a timeout
- API keys are stored in `.env` (excluded from git via `.gitignore`)
- Never commit `.env` or `agent_memory/runs/` to version control
