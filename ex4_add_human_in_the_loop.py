from typing import Annotated
from langchain.chat_models import init_chat_model
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
from typing_extensions import TypedDict
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt  # 인간 개입을 위한 모듈
from dotenv import load_dotenv
import os
load_dotenv()
os.environ["ANTHROPIC_API_KEY"] = os.getenv("ANTHROPIC_API_KEY")
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")

llm = init_chat_model("anthropic:claude-3-5-sonnet-latest")

class State(TypedDict):
    messages: Annotated[list, add_messages]

graph_builder = StateGraph(State)

# 인간 전문가 지원 요청을 위한 사용자 정의 도구
@tool
def human_assistance(query: str) -> str:
    """Request assistance from a human."""
    # interrupt()로 실행을 중단하고 인간의 입력을 기다림
    human_response = interrupt({"query": query})
    return human_response["data"]

# 사용 가능한 도구들 설정
tool = TavilySearch(max_results=2)  # 웹 검색 도구
tools = [tool, human_assistance]   # 웹 검색 + 인간 지원
# LLM에 도구 기능을 바인딩 (AI가 필요시 도구들을 사용할 수 있게 함)
llm_with_tools = llm.bind_tools(tools)

def chatbot(state: State):
    message = llm_with_tools.invoke(state["messages"])
    # 한 번에 하나의 도구만 호출하도록 제한 (안전성 확보)
    assert(len(message.tool_calls) <= 1)
    return {"messages": [message]}

# 그래프에 챗봇 노드 추가
graph_builder.add_node("chatbot", chatbot)

# 도구 실행을 위한 미리 구축된 노드 생성 (웹 검색 + 인간 지원)
tool_node = ToolNode(tools=tools)
graph_builder.add_node("tools", tool_node)

# 조건부 엣지 설정: AI가 도구 사용이 필요하다고 판단하면 tools 노드로 이동
graph_builder.add_conditional_edges(
    "chatbot",
    tools_condition,
)

# 도구 실행 후 다시 챗봇으로 돌아가는 연결
graph_builder.add_edge("tools", "chatbot")
# 시작점에서 챗봇으로 연결
graph_builder.add_edge(START, "chatbot")

# 메모리 기능 추가: 런타임 동안 대화 내용을 기억
memory = InMemorySaver()
# 메모리 체크포인터와 함께 그래프 컴파일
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

# 현재 상태 확인 - interrupt() 호출로 인해 실행이 중단된 상태
snapshot = graph.get_state(config)
print(f"현재 다음 노드: {snapshot.next}")  # tools 노드에서 대기 중

# 인간 전문가의 응답 시뮬레이션
human_response = (
    "안녕하세요! 전문가들이 도움을 드리겠습니다! AI 에이전트 구축을 위해서는 LangGraph를 확인해보시기를 권장합니다."
    " 단순한 자율 에이전트보다 훨씬 더 안정적이고 확장 가능합니다."
)

print("인간 전문가 응답 제공:")
# Command(resume=...)로 중단된 실행을 재개하며 인간의 응답 전달
human_command = Command(resume={"data": human_response})

# 인간 응답을 받아 그래프 실행 재개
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
print(f"다음 노드: {final_snapshot.next}")  # None이면 완료된 상태
print(f"스레드 ID: {final_snapshot.config['configurable']['thread_id']}")