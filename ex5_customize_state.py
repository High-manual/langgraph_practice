from typing import Annotated

from langchain.chat_models import init_chat_model
from langchain_tavily import TavilySearch
from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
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
    name: str
    birthday: str

@tool
def human_assistance(
    name: str, birthday: str, tool_call_id: Annotated[str, InjectedToolCallId]
) -> str:
    """Request assistance from a human."""
    human_response = interrupt(
        {
            "question": "Is this correct?",
            "name": name,
            "birthday": birthday,
        },
    )
    if human_response.get("correct", "").lower().startswith("y"):
        verified_name = name
        verified_birthday = birthday
        response = "Correct"
    else:
        verified_name = human_response.get("name", name)
        verified_birthday = human_response.get("birthday", birthday)
        response = f"Made a correction: {human_response}"

    state_update = {
        "name": verified_name,
        "birthday": verified_birthday,
        "messages": [ToolMessage(response, tool_call_id=tool_call_id)],
    }
    return Command(update=state_update)


tool = TavilySearch(max_results=2)
tools = [tool, human_assistance]
llm_with_tools = llm.bind_tools(tools)

def chatbot(state: State):
    message = llm_with_tools.invoke(state["messages"])
    assert(len(message.tool_calls) <= 1)
    return {"messages": [message]}

graph_builder = StateGraph(State)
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

# 첫 번째 대화 테스트 - LangGraph 출시 날짜 조회
user_input = (
    "LangGraph가 언제 출시되었는지 찾아볼 수 있나요? "
    "답을 찾으면 검토를 위해 human_assistance 도구를 사용해주세요."
)
config = {"configurable": {"thread_id": "1"}}

print("첫 번째 대화 - LangGraph 출시 날짜 조회:")
events = graph.stream(
    {"messages": [{"role": "user", "content": user_input}]},
    config,
    stream_mode="values",
)
for event in events:
    if "messages" in event:
        event["messages"][-1].pretty_print()

print("\n" + "="*50 + "\n")

# 인간 개입 명령어 전송
print("인간 개입 명령어 전송:")
human_command = Command(
    resume={
        "name": "LangGraph",
        "birthday": "Jan 17, 2024",
    },
)

events = graph.stream(human_command, config, stream_mode="values")
for event in events:
    if "messages" in event:
        event["messages"][-1].pretty_print()

print("\n" + "="*30 + "\n")

# 상태 검사 1
print("현재 상태 (인간 개입 후):")
snapshot = graph.get_state(config)
state_info = {k: v for k, v in snapshot.values.items() if k in ("name", "birthday")}
print(f"이름: {state_info.get('name', 'N/A')}")
print(f"생일: {state_info.get('birthday', 'N/A')}")

print("\n" + "="*30 + "\n")

# 상태 업데이트 테스트
print("상태 업데이트 - 이름 수정:")
graph.update_state(config, {"name": "LangGraph (라이브러리)"})
snapshot = graph.get_state(config)

state_info = {k: v for k, v in snapshot.values.items() if k in ("name", "birthday")}
print(f"수정된 이름: {state_info.get('name', 'N/A')}")
print(f"생일: {state_info.get('birthday', 'N/A')}")

print("\n" + "="*50 + "\n")

# 최종 상태 확인
print("최종 스레드 상태:")
print(f"전체 상태: {snapshot}")
print(f"메시지 수: {len(snapshot.values['messages'])}")
print(f"다음 노드: {snapshot.next}")
print(f"스레드 ID: {snapshot.config['configurable']['thread_id']}")