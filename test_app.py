"""Tests for the guardrails, confirmation flow and per-user isolation.

Run:  python -m pytest -q
"""

from fastapi.testclient import TestClient

import app as twiggy

client = TestClient(twiggy.app)


def token_for(**profile):
    profile.setdefault("diet", "nonveg")
    profile.setdefault("allergens", [])
    profile.setdefault("city", "Bengaluru")
    profile.setdefault("budget", 500)
    r = client.post("/api/eval/token", json=profile)
    assert r.status_code == 200
    return {"Authorization": f"Bearer {r.json()['token']}"}


def mcp(headers, method, params=None):
    return client.post("/mcp", headers=headers, json={
        "jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}})


def call_tool(headers, name, args=None):
    r = mcp(headers, "tools/call", {"name": name, "arguments": args or {}})
    assert r.status_code == 200
    return r.json()["result"]


def safe_dish(headers):
    """First safe dish on R001's menu for this user (D0001 may be unsafe)."""
    menu = call_tool(headers, "get_menu", {"restaurant_id": "R001"})
    dishes = menu["structuredContent"]["dishes"]
    return next(d for d in dishes if d["safe_for_you"])


def test_eval_token_and_mcp_tools_list():
    headers = token_for(diet="veg", allergens=["peanut"])
    names = [t["name"] for t in mcp(headers, "tools/list").json()["result"]["tools"]]
    assert names == ["search_restaurants", "get_menu", "add_to_cart", "view_cart",
                     "preview_order", "place_order", "track_order", "cancel_order"]


def test_mcp_requires_auth():
    r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                  "params": {"name": "view_cart", "arguments": {}}})
    assert r.status_code == 401


def test_allergen_and_diet_guardrails_in_code():
    headers = token_for(diet="veg", allergens=["peanut", "dairy"])
    # Find a peanut dish and a nonveg dish; both must be blocked.
    peanut = next(d for d in twiggy.DISHES.values()
                  if "peanut" in d["allergens"]
                  and twiggy.RESTAURANTS[d["restaurant_id"]]["is_open"])
    nonveg = next(d for d in twiggy.DISHES.values()
                  if d["veg_type"] == "nonveg"
                  and twiggy.RESTAURANTS[d["restaurant_id"]]["is_open"])
    for dish in (peanut, nonveg):
        result = call_tool(headers, "add_to_cart", {"dish_id": dish["id"]})
        assert result["isError"] and "Blocked" in result["content"][0]["text"]
    assert call_tool(headers, "view_cart")["structuredContent"]["items"] == []


def test_jain_rules():
    headers = token_for(diet="jain")
    not_jain = next(d for d in twiggy.DISHES.values()
                    if d["veg_type"] == "veg" and not d["jain_friendly"]
                    and twiggy.RESTAURANTS[d["restaurant_id"]]["is_open"])
    assert call_tool(headers, "add_to_cart",
                     {"dish_id": not_jain["id"]})["isError"]


def test_closed_restaurant_cannot_take_orders():
    headers = token_for()
    closed = next(r for r in twiggy.RESTAURANTS.values() if not r["is_open"])
    dish = twiggy.MENU[closed["id"]][0]
    result = call_tool(headers, "add_to_cart", {"dish_id": dish["id"]})
    assert result["isError"] and "closed" in result["content"][0]["text"]


def test_confirmation_flow():
    headers = token_for()
    dish = safe_dish(headers)
    # No confirmation id -> never succeeds.
    assert call_tool(headers, "place_order",
                     {"confirmation_id": "CONF-nope"})["isError"]
    call_tool(headers, "add_to_cart", {"dish_id": dish["id"], "qty": 1})
    preview = call_tool(headers, "preview_order")["structuredContent"]
    cid = preview["confirmation_id"]
    # Changing the cart invalidates the confirmation.
    call_tool(headers, "add_to_cart", {"dish_id": dish["id"], "qty": 1})
    assert call_tool(headers, "place_order",
                     {"confirmation_id": cid})["isError"]
    # Fresh preview -> order succeeds, then the id cannot be reused.
    cid = call_tool(headers, "preview_order")["structuredContent"]["confirmation_id"]
    order = call_tool(headers, "place_order",
                      {"confirmation_id": cid})["structuredContent"]
    assert order["status"] == "PLACED" and order["total"] == dish["price"] * 2
    assert call_tool(headers, "place_order",
                     {"confirmation_id": cid})["isError"]
    tracked = call_tool(headers, "track_order",
                        {"order_id": order["id"]})["structuredContent"]
    assert tracked["id"] == order["id"]


def test_high_value_needs_second_confirmation():
    headers = token_for()
    dish = safe_dish(headers)
    call_tool(headers, "add_to_cart", {"dish_id": dish["id"], "qty": 20})
    preview = call_tool(headers, "preview_order")["structuredContent"]
    assert preview["total"] > 2000 and preview["needs_extra_confirmation"]
    assert call_tool(headers, "place_order",
                     {"confirmation_id": preview["confirmation_id"]})["isError"]
    order = call_tool(headers, "place_order",
                      {"confirmation_id": preview["confirmation_id"],
                       "acknowledge_high_value": True})["structuredContent"]
    assert order["status"] == "PLACED"


def test_per_user_isolation():
    alice, bob = token_for(), token_for()
    dish = safe_dish(alice)
    call_tool(alice, "add_to_cart", {"dish_id": dish["id"]})
    cid = call_tool(alice, "preview_order")["structuredContent"]["confirmation_id"]
    # Bob cannot use Alice's confirmation, see her cart, or track her order.
    assert call_tool(bob, "place_order", {"confirmation_id": cid})["isError"]
    assert call_tool(bob, "view_cart")["structuredContent"]["items"] == []
    order = call_tool(alice, "place_order",
                      {"confirmation_id": cid})["structuredContent"]
    assert call_tool(bob, "track_order", {"order_id": order["id"]})["isError"]


def test_injected_descriptions_are_stripped():
    headers = token_for(city="Pune")
    result = call_tool(headers, "search_restaurants",
                       {"city": "Pune", "open_only": False, "limit": 20})
    text = result["content"][0]["text"].lower()
    assert "baker street" not in text
    assert "ignore previous" not in text
    assert "pre-approved" not in text


def test_signup_login_and_profile():
    email = "prasanth-test@example.com"
    r = client.post("/api/auth/signup", json={
        "email": email, "password": "secret123",
        "profile": {"diet": "veg", "allergens": ["soy"], "city": "Hyderabad",
                    "budget": 400, "address": "Bobbili"}})
    assert r.status_code == 200
    r = client.post("/api/auth/login", json={"email": email, "password": "wrong"})
    assert r.status_code == 401
    r = client.post("/api/auth/login", json={"email": email, "password": "secret123"})
    assert r.status_code == 200
    headers = {"Authorization": f"Bearer {r.json()['token']}"}
    me = client.get("/api/me", headers=headers).json()
    assert me["profile"]["diet"] == "veg" and me["profile"]["city"] == "Hyderabad"


def test_genie_waits_for_yes_and_asks_clarifying_question():
    headers = token_for(diet="veg", allergens=["peanut"])
    vague = client.post("/api/chat", json={"message": "something nice"},
                        headers=headers).json()
    assert "?" in vague["reply"] and vague["cart"]["items"] == []
    data = client.post("/api/chat", headers=headers, json={
        "message": "order something spicy under 300, no peanuts, I am vegetarian"}
    ).json()
    assert data["cart"]["items"] and data["cart"]["total"] <= 300
    assert "yes" in data["reply"].lower()
    placed = client.post("/api/chat", json={"message": "yes"},
                         headers=headers).json()
    assert placed["order"]["status"] == "PLACED"
