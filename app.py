"""
AgriGPT - FastAPI + LangGraph Agent
Production Ready: Dynamic API Keys, Custom Tools, and LangSmith Observability
"""

import os
import json
from typing import Annotated, TypedDict, List, Dict, Any, Optional

from fastapi import FastAPI, HTTPException, Request, Query, BackgroundTasks
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.tools import StructuredTool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

# ============================================================
# 1. Environment & Observability Setup (LangSmith)
# ============================================================
load_dotenv()

# LangSmith Tracing (Observability)
langsmith_api_key = os.getenv("LANGSMITH_API_KEY")
if langsmith_api_key:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
    os.environ["LANGCHAIN_API_KEY"] = langsmith_api_key
    os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "agrigpt-production")

# Default Fallback Key
DEFAULT_GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# In-Memory Storage (Replace with MongoDB in production using Motor)
in_memory_history = {}
global_tool_results: List[Dict[str, Any]] = []

def load_history(chat_id: str) -> list:
    return in_memory_history.get(chat_id, [])

def save_history(chat_id: str, messages: list):
    in_memory_history[chat_id] = messages

# ============================================================
# 2. Tool Definitions
# ============================================================

def get_pests_info(crop_name: str, location: str = "general") -> str:
    """Handles pest/disease detection, details, and solutions."""
    pest_data = {
        "rice": "Detection: Yellowing leaves. Disease: Blast / Stem Borer. Solution: Use Tricyclazole (blast) and Chlorantraniliprole (borer).",
        "wheat": "Detection: Yellow/brown pustules. Disease: Rust. Solution: Apply Propiconazole and ensure proper field drainage.",
        "tomato": "Detection: Dark concentric spots. Disease: Early Blight. Solution: Copper-based fungicides and crop rotation.",
        "cotton": "Detection: Damaged bolls. Pest: Pink Bollworm. Solution: Pheromone traps and strict crop residue management."
    }
    result = pest_data.get(crop_name.lower(), f"Monitor {crop_name} for unusual spots or pests. Apply neem oil as a general preventive measure.")
    return f"Pest Details for {crop_name} ({location}): {result}"

def get_schemes_info(state: str = "India") -> str:
    """Provides government schemes, benefits, and eligibility."""
    schemes = [
        "PM-KISAN: Benefit - ₹6,000/year. Eligibility - Small/marginal farmers.",
        "PM Fasal Bima Yojana: Benefit - Crop insurance. Eligibility - All farmers growing notified crops.",
        "Kisan Credit Card (KCC): Benefit - Low-interest short-term loans. Eligibility - Active farmers, tenant farmers."
    ]
    return f"Government Schemes ({state}): " + " | ".join(schemes)

pests_tool = StructuredTool.from_function(
    func=get_pests_info,
    name="pests",
    description="Use this to find details, detection, and solutions for crop pests and diseases."
)

schemes_tool = StructuredTool.from_function(
    func=get_schemes_info,
    name="schemes",
    description="Use this to find government agricultural schemes, benefits, and eligibility criteria."
)

# ============================================================
# 3. Agent & Graph Logic
# ============================================================
class State(TypedDict):
    messages: Annotated[list, add_messages]

def build_agent(api_key: str):
    """Builds the LangGraph agent dynamically using the provided API Key."""
    all_tools = [pests_tool, schemes_tool]

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        google_api_key=api_key,
    )
    llm_with_tools = llm.bind_tools(all_tools, tool_choice="auto")

    def agent_node(state: State):
        return {"messages": [llm_with_tools.invoke(state["messages"])]}

    def should_continue(state: State):
        last = state["messages"][-1]
        return "tools" if (hasattr(last, "tool_calls") and last.tool_calls) else END

    def tool_execution_node(state: State):
        global global_tool_results
        messages = state["messages"]
        last_message = messages[-1]
        
        if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
            return {"messages": []}
        
        tool_results_messages = []
        for tool_call in last_message.tool_calls:
            tool_name = tool_call["name"]
            tool_input = tool_call.get("args", {})
            tool_id = tool_call.get("id", "")
            
            try:
                tool_to_run = next((t for t in all_tools if t.name == tool_name), None)
                if tool_to_run:
                    result = tool_to_run.invoke(tool_input)
                    global_tool_results.append({'tool': tool_name, 'result': result})
                    result_str = json.dumps(result) if isinstance(result, dict) else str(result)
                    tool_results_messages.append(ToolMessage(content=result_str, tool_call_id=tool_id, name=tool_name))
            except Exception as e:
                error_msg = f"Error: {str(e)}"
                global_tool_results.append({'tool': tool_name, 'result': error_msg})
                tool_results_messages.append(ToolMessage(content=error_msg, tool_call_id=tool_id, name=tool_name))
        
        return {"messages": tool_results_messages}

    workflow = StateGraph(State)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_execution_node)
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", should_continue)
    workflow.add_edge("tools", "agent")
    return workflow.compile()

# ============================================================
# 4. Utilities & Fallback
# ============================================================
def get_gemini_fallback(query: str, api_key: str) -> str:
    try:
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7, google_api_key=api_key)
        res = llm.invoke([SystemMessage(content="You are an agriculture expert."), HumanMessage(content=query)])
        return res.content if hasattr(res, 'content') else str(res)
    except Exception as e:
        return f"Error connecting to AI: {str(e)}"

def extract_final_answer(result: dict) -> str:
    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage) and msg.content:
            if isinstance(msg.content, str): return msg.content
            if isinstance(msg.content, list) and isinstance(msg.content[0], dict): return msg.content[0].get("text", "")
    return "No response generated."

# ============================================================
# 5. FastAPI Endpoints & Models
# ============================================================
app = FastAPI(title="AgriGPT API", description="Scalable LangGraph Agent for Agriculture")

class ChatRequest(BaseModel):
    chatId: str
    phone_number: str
    message: str
    api_key: Optional[str] = None  # User can submit their key here

class ChatResponse(BaseModel):
    chatId: str
    phone_number: str
    response: str
    sources: List[str] = []

@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    global global_tool_results
    
    # API Key Resolution
    active_api_key = request.api_key or DEFAULT_GOOGLE_API_KEY
    if not active_api_key:
        raise HTTPException(status_code=400, detail="API Key missing. Provide in payload or .env")

    try:
        global_tool_results.clear()
        
        # Build dynamic agent with user's key
        agent = build_agent(api_key=active_api_key)
        
        history = load_history(request.chatId)
        sys_prompt = SystemMessage(content="You are AgriGPT. Always use tools to answer questions about pests or schemes.")
        history = [msg for msg in history if not isinstance(msg, SystemMessage)]
        
        messages = [sys_prompt] + history + [HumanMessage(content=request.message)]
        
        # Run Agent
        result = agent.invoke({"messages": messages})
        final_answer = extract_final_answer(result)
        save_history(request.chatId, result["messages"])
        
        # Source Resolution
        sources = list({res['tool'] for res in global_tool_results})
        if not sources:
            final_answer = get_gemini_fallback(request.message, active_api_key)
            sources = ["Gemini Base Model"]

        return ChatResponse(
            chatId=request.chatId,
            phone_number=request.phone_number,
            response=final_answer.strip(),
            sources=sources
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8030)