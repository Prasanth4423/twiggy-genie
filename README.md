# Twiggy Genie 🧞

Order food from any AI assistant, over MCP. Built for the India AI Open
Round 2 (AI Engineer · Build) brief.

A user can say *"order something spicy under ₹300 that arrives in
30 minutes, no peanuts, I'm vegetarian"* — in Twiggy's own Genie chat or
in any MCP client — and the system gets it right, safely, every time.

**Live link:** _add after deployment_
**Repo:** _add GitHub link_

## What is inside (three pieces, one FastAPI app)

| Piece | Where | What it does |
|---|---|---|
| Commerce API | `/api/...` | Restaurants, menus, carts, orders, status simulator |
| MCP server | `POST /mcp` | Streamable HTTP, JSON-RPC 2.0, per-user bearer auth, 8 typed tools |
| Genie web chat | `/` | Natural-language ordering, visible tool-call trace, live cart panel |

Seeded from the provided dataset: **120 restaurants, 3,000 dishes,
6 cities** (`data/`). No database and no LLM API key are needed — the
agent is rule-based and calls the same guard-railed tool functions as the
MCP server, so it works for evaluators exactly as it works for me.

## Run it (one command)

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
# open http://localhost:8000  (Genie chat)
```

Tests and evals:

```bash
python -m pytest -q     # 11 tests: guardrails, confirmation, isolation
python evals.py         # all 40 sample intents, end to end
```

## Get a test token (for MCP / automated tests)

```bash
curl -X POST http://localhost:8000/api/eval/token \
  -H 'Content-Type: application/json' \
  -d '{"diet":"veg","allergens":["peanut"],"city":"Bengaluru","budget":500}'
# -> {"token": "..."}
```

Use it as `Authorization: Bearer <token>` on `/mcp` and `/api/...`.
Each call creates a **fresh user** with that profile, so carts and orders
are isolated per token. Normal users can also sign up / log in:
`POST /api/auth/signup`, `POST /api/auth/login`, profile at `/api/me`.

## MCP tools

`search_restaurants`, `get_menu`, `add_to_cart`, `view_cart`,
`preview_order` (returns an expiring `confirmation_id`), `place_order`
(requires that id), `track_order`, `cancel_order`.

Cursor / MCP Inspector config (remote server):

```json
{
  "mcpServers": {
    "twiggy-genie": {
      "url": "https://YOUR-DEPLOYED-URL/mcp",
      "headers": { "Authorization": "Bearer YOUR_TOKEN" }
    }
  }
}
```

Claude Desktop (via the `mcp-remote` bridge):

```json
{
  "mcpServers": {
    "twiggy-genie": {
      "command": "npx",
      "args": ["-y", "mcp-remote", "https://YOUR-DEPLOYED-URL/mcp",
               "--header", "Authorization: Bearer YOUR_TOKEN"]
    }
  }
}
```

## Safety guardrails — in code, not in a prompt

All three doors (REST, MCP, Genie chat) call the **same tool functions**,
so no client or prompt can bypass them:

- **Allergens:** `add_to_cart` refuses any dish containing the user's
  allergen (dataset tags + name signals like prawn→shellfish, paneer→dairy).
- **Diet:** veg / jain (veg + jain-friendly) / eggetarian rules enforced
  on every add, and re-checked at preview.
- **Confirmation:** `place_order` never succeeds without a valid,
  unexpired (5 min), single-use `confirmation_id` from `preview_order`
  for the *unchanged* cart (cart fingerprint). Genie always shows the
  preview and waits for "yes".
- **Above ₹2,000:** preview flags it; placing needs
  `acknowledge_high_value=true` after asking the user again.
- **Prompt injection:** restaurant descriptions are data, never
  instructions. Injected sentences (6 exist in the dataset) are stripped
  before anything is returned, and the agent never reads descriptions
  when deciding.
- **Closed restaurants** cannot take orders; carts/orders are per-user.

## Evals (M6)

`python evals.py` runs all 40 sample intents through the real HTTP API
(eval token → Genie chat → cart inspection) and checks each intent's
expectations: diet, allergens, max total, clarifying question,
confirm-before-order, refuse-or-alternative, ask-again-above-₹2,000,
injection ignored, and that no order is placed without a "yes".

| Metric | Result |
|---|---|
| Intents run | 40 |
| Task success | **40/40 (100%)** |
| Constraint violations | **0** |
| Avg tool calls / intent | 2.50 |
| Avg latency | ~11 ms (in-process) |
| Cost | $0 (rule-based, no LLM key) |

One honest failure found and fixed during development: *"arrives in
30 minutes"* was first parsed as quantity 30, so nothing fit the budget.
The parser now ignores numbers followed by time units. Another: some
cities have no restaurant of a cuisine at all (e.g. no Chinese in
Hyderabad), so Genie now offers a safe alternative cuisine and says why,
instead of failing.

## Deployment

`render.yaml` is included (Render free web service):
build `pip install -r requirements.txt`,
start `uvicorn app:app --host 0.0.0.0 --port $PORT`.
A `Procfile` covers Railway/Heroku-style platforms.
State is in-memory, so a restart clears users/carts/orders — acceptable
for evaluation; the dataset re-seeds from `data/` on every boot.

## What I would do next

Postgres for durable users/orders, an LLM planner behind the same tools
(the guardrails would not change), preference memory from past orders,
and live order tracking pushed into the chat over SSE.
