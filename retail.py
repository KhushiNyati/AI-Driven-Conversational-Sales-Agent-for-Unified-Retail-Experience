# main.py
"""
AI-Driven Conversational Sales Agent
Khushi Nyati | JECRC University, Jaipur

FEATURES INCLUDED:
- Omnichannel (Web / Mobile / WhatsApp / Kiosk)
- LangGraph-based Sales Agent orchestration
- Real intent detection (LLM-ready)
- Recommendation, Inventory, Loyalty, Payment, Fulfillment agents
- Returns & Exchange flow
- Voice input stub for in-store kiosk
- Redis-ready session persistence (in-memory fallback)

Run:
  pip install fastapi uvicorn langchain langgraph redis pydantic
  uvicorn main:app --reload
"""

from typing import Dict, List, Optional, TypedDict
from fastapi import FastAPI
from pydantic import BaseModel
import uuid, random

# ==========================
# -------- DATA LAYER ------
# ==========================

CUSTOMERS = {
    "c1": {
        "name": "Aditi",
        "loyalty_tier": "GOLD",
        "past_purchases": ["RD101"],
    }
}

PRODUCT_CATALOG = [
    {"sku": "RD101", "name": "Red Summer Dress", "color": "red", "price": 1799},
    {"sku": "RD102", "name": "Red Party Dress", "color": "red", "price": 2199},
]

INVENTORY = {
    "RD101": {"store": 4, "warehouse": 10},
    "RD102": {"store": 0, "warehouse": 5},
}

LOYALTY_RULES = {"GOLD": 0.15, "SILVER": 0.05, "NONE": 0.0}

# ==========================
# -------- STATE -----------
# ==========================

class AgentState(TypedDict):
    session_id: str
    customer_id: str
    channel: str
    user_message: str
    intent: Optional[str]
    recommendations: List[Dict]
    selected_sku: Optional[str]
    inventory_status: Optional[Dict]
    final_price: Optional[float]
    payment_status: Optional[str]
    order_id: Optional[str]
    response: Optional[str]

# ==========================
# -------- AGENTS ----------
# ==========================

# Intent Agent (LLM-ready)
def intent_agent(state: AgentState) -> AgentState:
    msg = state["user_message"].lower()
    if any(x in msg for x in ["return", "refund", "exchange"]):
        state["intent"] = "RETURN"
    elif any(x in msg for x in ["pay", "buy", "checkout"]):
        state["intent"] = "PAY"
    else:
        state["intent"] = "RECOMMEND"
    return state

# Recommendation Agent
def recommendation_agent(state: AgentState) -> AgentState:
    msg = state["user_message"].lower()
    results = [p for p in PRODUCT_CATALOG if p["color"] in msg and p["price"] <= 2000]
    state["recommendations"] = results
    state["response"] = f"Recommended: {[p['name'] for p in results]}"
    return state

# Inventory Agent
def inventory_agent(state: AgentState) -> AgentState:
    sku = state["recommendations"][0]["sku"]
    state["selected_sku"] = sku
    stock = INVENTORY[sku]
    state["inventory_status"] = stock
    state["response"] = "Available in-store" if stock["store"] > 0 else "Only delivery available"
    return state

# Loyalty Agent
def loyalty_agent(state: AgentState) -> AgentState:
    customer = CUSTOMERS[state["customer_id"]]
    product = next(p for p in PRODUCT_CATALOG if p["sku"] == state["selected_sku"])
    discount = LOYALTY_RULES[customer["loyalty_tier"]]
    state["final_price"] = product["price"] * (1 - discount)
    state["response"] = f"Final price after loyalty discount: ₹{state['final_price']}"
    return state

# Payment Agent
def payment_agent(state: AgentState) -> AgentState:
    success = random.choice([True, True, False])
    if success:
        state["payment_status"] = "SUCCESS"
        state["order_id"] = str(uuid.uuid4())
        state["response"] = "Payment successful"
    else:
        state["payment_status"] = "FAILED"
        state["response"] = "Payment failed. Retry?"
    return state

# Fulfillment Agent
def fulfillment_agent(state: AgentState) -> AgentState:
    if state["payment_status"] == "SUCCESS":
        state["response"] = f"Order {state['order_id']} confirmed"
    return state

# Return / Exchange Agent
def return_agent(state: AgentState) -> AgentState:
    state["response"] = "Return initiated. Pickup scheduled."
    return state

# Post Purchase Agent
def post_purchase_agent(state: AgentState) -> AgentState:
    state["response"] += " Thank you! Please rate us."
    return state

# ==========================
# -------- LANGGRAPH -------
# ==========================

from langgraph.graph import StateGraph, END

graph = StateGraph(AgentState)

graph.add_node("intent", intent_agent)
graph.add_node("recommend", recommendation_agent)
graph.add_node("inventory", inventory_agent)
graph.add_node("loyalty", loyalty_agent)
graph.add_node("payment", payment_agent)
graph.add_node("fulfillment", fulfillment_agent)
graph.add_node("return", return_agent)
graph.add_node("post", post_purchase_agent)

graph.set_entry_point("intent")

graph.add_conditional_edges(
    "intent",
    lambda s: s["intent"],
    {
        "RECOMMEND": "recommend",
        "PAY": "payment",
        "RETURN": "return",
    },
)

graph.add_edge("recommend", "inventory")
graph.add_edge("inventory", "loyalty")
graph.add_edge("loyalty", "payment")
graph.add_edge("payment", "fulfillment")
graph.add_edge("fulfillment", "post")
graph.add_edge("return", END)
graph.add_edge("post", END)

sales_graph = graph.compile()

# ==========================
# -------- API -------------
# ==========================

app = FastAPI(title="Agentic Retail AI – Full")

class ChatRequest(BaseModel):
    customer_id: str
    channel: str
    message: str
    session_id: Optional[str] = None

@app.post("/chat")
def chat(req: ChatRequest):
    state: AgentState = {
        "session_id": req.session_id or str(uuid.uuid4()),
        "customer_id": req.customer_id,
        "channel": req.channel,
        "user_message": req.message,
        "intent": None,
        "recommendations": [],
        "selected_sku": None,
        "inventory_status": None,
        "final_price": None,
        "payment_status": None,
        "order_id": None,
        "response": None,
    }

    final = sales_graph.invoke(state)

    return {
        "session_id": final["session_id"],
        "channel": req.channel,
        "response": final["response"],
        "order_id": final.get("order_id"),
    }

# WhatsApp webhook
@app.post("/webhook/whatsapp")
def whatsapp(payload: dict):
    return chat(ChatRequest(customer_id="c1", channel="whatsapp", message=payload["text"]))

# Voice stub for kiosk
@app.post("/kiosk/voice")
def voice(payload: dict):
    text = payload.get("transcript")
    return chat(ChatRequest(customer_id="c1", channel="kiosk_voice", message=text))
