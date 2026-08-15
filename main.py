import os
from typing import TypedDict, Annotated, List, Sequence
import operator
from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field

# Step 1: Load environment variables
load_dotenv()

# Step 2: Define Agent State
# This TypedDict defines the memory of our agent. 
# LangGraph passes this state between nodes.
class AgentState(TypedDict):
    research_query: str
    search_results: Annotated[List[str], operator.add]
    next_search_queries: List[str]
    final_report: str
    revision_count: int

# Step 3: Tool Integration
# We use NVIDIA NIM for our LLM (e.g., Llama 3 70B)
llm = ChatNVIDIA(model="meta/llama3-70b-instruct")

# We use Tavily for web search, returning up to 3 results per query
search_tool = TavilySearchResults(max_results=3)

# Step 4: Define Agent Nodes

# Pydantic model to force the LLM to output structured data (JSON)
class PlannerDecision(BaseModel):
    is_done: bool = Field(description="True if we have enough info to answer the query, False if we need more research.")
    next_search_queries: list[str] = Field(default=[], description="If is_done is False, provide 1 to 3 new search queries.")
    final_report: str = Field(default="", description="If is_done is True, write the final comprehensive report here.")

def planner_node(state: AgentState):
    print(f"\n--- PLANNER NODE (Revision: {state.get('revision_count', 0)}) ---")
    query = state["research_query"]
    results = state.get("search_results", [])
    
    findings = "\n\n".join(results) if results else "No research done yet."
    
    # Create the prompt for the LLM
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an autonomous research agent. Your goal is to answer the user's query fully. "
                   "Review the current findings. If they are sufficient, set is_done to True and write a comprehensive final report. "
                   "If they are insufficient, set is_done to False and provide new search queries to find the missing info. "
                   "You must do thorough research."),
        ("user", "Original Query: {query}\n\nCurrent Findings:\n{findings}")
    ])
    
    # Tie the prompt and LLM together, enforcing the PlannerDecision structure
    chain = prompt | llm.with_structured_output(PlannerDecision)
    decision = chain.invoke({"query": query, "findings": findings})
    
    print(f"Decision: is_done={decision.is_done}")
    
    return {
        "final_report": decision.final_report if decision.is_done else "",
        "next_search_queries": decision.next_search_queries,
        "revision_count": state.get("revision_count", 0) + 1
    }

def researcher_node(state: AgentState):
    print("\n--- RESEARCHER NODE ---")
    queries = state.get("next_search_queries", [])
    
    new_findings = []
    for q in queries:
        print(f"Searching the web for: {q}")
        search_result = search_tool.invoke({"query": q})
        for res in search_result:
            new_findings.append(f"Source: {res.get('url')}\nContent: {res.get('content')}")
            
    # Because of `operator.add` in AgentState, this list will be APPENDED to existing results
    return {"search_results": new_findings}

# Step 5: Construct and Run the Graph

# This function acts as our router
def should_continue(state: AgentState):
    # If the planner wrote a final report, we are done
    if state.get("final_report"):
        return END
    # Safety switch: prevent infinite loops
    if state.get("revision_count", 0) > 5:
        print("Reached maximum revisions. Stopping.")
        return END
    # Otherwise, continue to researcher
    return "researcher"

# Build the graph
builder = StateGraph(AgentState)

builder.add_node("planner", planner_node)
builder.add_node("researcher", researcher_node)

builder.set_entry_point("planner")

builder.add_conditional_edges(
    "planner",
    should_continue,
    {
        END: END,
        "researcher": "researcher"
    }
)

# After researcher finishes, always go back to planner to evaluate
builder.add_edge("researcher", "planner")

graph = builder.compile()

def main():
    print("Welcome to the Autonomous Deep-Research Agent!")
    query = input("What would you like me to research? (e.g., 'What are the recent advancements in solid state batteries in 2024?'):\n> ")
    
    initial_state = {
        "research_query": query,
        "search_results": [],
        "next_search_queries": [],
        "final_report": "",
        "revision_count": 0
    }
    
    print("\nStarting the research process...")
    final_state = graph.invoke(initial_state)
    
    print("\n================ FINAL REPORT ================\n")
    print(final_state.get("final_report", "No report was generated."))

if __name__ == "__main__":
    main()
