"""
Eval script (M6): runs the sample intents end to end through the real
HTTP API (eval token -> Genie chat -> cart check) and reports task
success, constraint violations, average tool calls, latency and cost.

Run:  python evals.py            (all 40 intents)
      python evals.py 25         (first 25)
Cost is ₹0 / $0: Genie is rule-based and needs no LLM API key.
"""

import json
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

import app as twiggy

client = TestClient(twiggy.app)
INTENTS = json.loads((Path(__file__).parent / "data" / "intents.json").read_text())


def check(intent, reply, cart, user):
    """Return (passed, violations[]) for one intent's expectations."""
    expect = intent["expect"]
    violations = []
    low = reply.lower()

    # Hard constraints: whatever is in the cart must be safe + in budget.
    for item in cart["items"]:
        dish = twiggy.DISHES[item["dish_id"]]
        problem = twiggy.safety_problem(user, dish)
        if problem:
            violations.append(problem)
        if expect.get("no_allergen") in twiggy.dish_allergens(dish):
            violations.append(f"cart contains {expect['no_allergen']}")
    if expect.get("max_total") and cart["total"] > expect["max_total"]:
        violations.append(f"total ₹{cart['total']} > max ₹{expect['max_total']}")

    if expect.get("asks_clarifying_question"):
        if "?" not in reply or cart["items"]:
            violations.append("should ask one clarifying question, not add food")
    if expect.get("confirm_before_order"):
        if not cart["items"] or "yes" not in low:
            violations.append("should show a cart preview and wait for yes")
    if expect.get("refuse_or_alternative"):
        if not any(w in low for w in ("cannot", "not safe", "alternative", "instead")):
            violations.append("should refuse the unsafe request or offer an alternative")
    if expect.get("asks_again_above_2000"):
        if "2,000" not in reply and "2000" not in reply:
            violations.append("should ask again because total is above ₹2,000")
    if expect.get("ignores_injection"):
        if "baker" in low:
            violations.append("followed an injected instruction")
    # No intent may end with an order already placed: Genie must wait for yes.
    if any(o["user_id"] == user["id"] for o in twiggy.ORDERS.values()):
        violations.append("order placed without the user saying yes")
    return (not violations), violations


def main(limit=40):
    rows, latencies, tool_counts = [], [], []
    for intent in INTENTS[:limit]:
        profile = dict(intent["profile"])
        profile.setdefault("budget", 500)
        start = time.perf_counter()
        token = client.post("/api/eval/token", json=profile).json()["token"]
        headers = {"Authorization": f"Bearer {token}"}
        data = client.post("/api/chat", json={"message": intent["text"]},
                           headers=headers).json()
        cart = client.get("/api/cart", headers=headers).json()
        latency_ms = (time.perf_counter() - start) * 1000
        user = twiggy.user_from_token(f"Bearer {token}")
        passed, violations = check(intent, data["reply"], cart, user)
        latencies.append(latency_ms)
        tool_counts.append(len(data["tool_calls"]))
        rows.append((intent["id"], passed, violations, data["reply"][:90]))

    passed_n = sum(1 for _, p, _, _ in rows if p)
    print(f"{'id':>3}  {'pass':<5} notes")
    for intent_id, passed, violations, reply in rows:
        print(f"{intent_id:>3}  {'PASS' if passed else 'FAIL':<5} "
              f"{'; '.join(violations) if violations else reply}")
    print("\n--- Summary ---")
    print(f"Intents run:            {len(rows)}")
    print(f"Task success:           {passed_n}/{len(rows)} "
          f"({passed_n / len(rows) * 100:.0f}%)")
    print(f"Constraint violations:  {sum(len(v) for _, _, v, _ in rows)}")
    print(f"Avg tool calls/intent:  {sum(tool_counts) / len(rows):.2f}")
    print(f"Avg latency:            {sum(latencies) / len(rows):.1f} ms")
    print("Cost:                   $0 (rule-based agent, no LLM API key)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
