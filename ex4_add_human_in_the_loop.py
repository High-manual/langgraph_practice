from typing import Annotated
from langchain.chat_models import init_chat_model
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
from typing_extensions import TypedDict
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt
from dotenv import load_dotenv
import os
load_dotenv()
os.environ["ANTHROPIC_API_KEY"] = os.getenv("ANTHROPIC_API_KEY")
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")

llm = init_chat_model("anthropic:claude-3-5-sonnet-latest")

class State(TypedDict):
    messages: Annotated[list, add_messages]

graph_builder = StateGraph(State)

@tool
def human_assistance(query: str) -> str:
    """Request assistance from a human."""
    human_response = interrupt({"query": query})
    return human_response["data"]

tool = TavilySearch(max_results=2)
tools = [tool, human_assistance]
llm_with_tools = llm.bind_tools(tools)

def chatbot(state: State):
    message = llm_with_tools.invoke(state["messages"])
    assert(len(message.tool_calls) <= 1)
    return {"messages": [message]}

graph_builder.add_node("chatbot", chatbot)
tool_node = ToolNode(tools=tools)
graph_builder.add_node("tools", tool_node)
graph_builder.add_conditional_edges(
    "chatbot",
    tools_condition,
)
graph_builder.add_edge("tools", "chatbot")
graph_builder.add_edge(START, "chatbot")
memory = InMemorySaver()
graph = graph_builder.compile(checkpointer=memory)

# 첫 번째 대화 테스트 (인간 지원 요청)
user_input = "AI 에이전트 구축을 위한 전문가 지침이 필요합니다. 저를 위해 도움을 요청해 주실 수 있나요?"
config = {"configurable": {"thread_id": "1"}}

print("첫 번째 대화:")
events = graph.stream(
    {"messages": [{"role": "user", "content": user_input}]},
    config,
    stream_mode="values",
)
for event in events:
    if "messages" in event:
        event["messages"][-1].pretty_print()

print("\n" + "="*50 + "\n")

# 현재 상태 확인
snapshot = graph.get_state(config)
print(f"현재 다음 노드: {snapshot.next}")

# 인간 전문가의 응답
human_response = (
    "안녕하세요! 전문가들이 도움을 드리겠습니다! AI 에이전트 구축을 위해서는 LangGraph를 확인해보시기를 권장합니다."
    " 단순한 자율 에이전트보다 훨씬 더 안정적이고 확장 가능합니다."
)

print("인간 전문가 응답 제공:")
human_command = Command(resume={"data": human_response})

events = graph.stream(human_command, config, stream_mode="values")
for event in events:
    if "messages" in event:
        event["messages"][-1].pretty_print()

print("\n" + "="*50 + "\n")

# 최종 상태 검사
print("최종 상태:")
final_snapshot = graph.get_state(config)
print(f"전체 상태: {final_snapshot}")
print(f"메시지 수: {len(final_snapshot.values['messages'])}")
print(f"다음 노드: {final_snapshot.next}")
print(f"스레드 ID: {final_snapshot.config['configurable']['thread_id']}")