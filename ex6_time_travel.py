from typing import Annotated

from langchain.chat_models import init_chat_model
from langchain_tavily import TavilySearch
from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from dotenv import load_dotenv
import os
load_dotenv()
os.environ["ANTHROPIC_API_KEY"] = os.getenv("ANTHROPIC_API_KEY")
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")

llm = init_chat_model("anthropic:claude-3-5-sonnet-latest")

class State(TypedDict):
    messages: Annotated[list, add_messages]

graph_builder = StateGraph(State)

tool = TavilySearch(max_results=2)
tools = [tool]
llm_with_tools = llm.bind_tools(tools)

def chatbot(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

graph_builder.add_node("chatbot", chatbot)
tool_node = ToolNode(tools=[tool])
graph_builder.add_node("tools", tool_node)
graph_builder.add_conditional_edges(
    "chatbot",
    tools_condition,
)
graph_builder.add_edge("tools", "chatbot")
graph_builder.add_edge(START, "chatbot")
memory = InMemorySaver()
graph = graph_builder.compile(checkpointer=memory)

config = {"configurable": {"thread_id": "1"}}
events = graph.stream(
    {
        "messages": [
            {
                "role": "user",
                "content": (
                    "LangGraph를 배우고 있습니다. 이것에 대해서 조사를 좀 해주실 수 있나요?"
                ),
            },
        ],
    },
    config,
    stream_mode="values",
)
for event in events:
    if "messages" in event:
        event["messages"][-1].pretty_print()

print("\n" + "="*50 + "\n")
print("두 번째 대화:")
events = graph.stream(
    {
        "messages": [
            {
                "role": "user",
                "content": (
                    "네, 도움이 됩니다. 이걸로 자율 에이전트를 만들어 볼까 생각 중이에요!"
                ),
            },
        ],
    },
    config,
    stream_mode="values",
)
for event in events:
    if "messages" in event:
        event["messages"][-1].pretty_print()

print("\n" + "="*50 + "\n")

# 상태 히스토리 검색 및 특정 상태 선택
print("상태 히스토리 검색:")
to_replay = None
for state in graph.get_state_history(config):
    print(f"메시지 수: {len(state.values['messages'])}, 다음 노드: {state.next}")
    print("-" * 80)
    if len(state.values["messages"]) == 6:
        # 메시지 수가 6개인 특정 상태를 선택 (임의로 선택)
        to_replay = state

print(f"\n재생할 상태의 다음 노드: {to_replay.next}")
print(f"재생할 상태의 config: {to_replay.config}")

print("\n" + "="*50 + "\n")

# 선택된 상태에서 대화 재개 (Time Travel)
print("선택된 상태에서 대화 재개:")
# `to_replay.config`의 `checkpoint_id`는 체크포인터에 저장된 상태에 해당됩니다.
for event in graph.stream(None, to_replay.config, stream_mode="values"):
    if "messages" in event:
        event["messages"][-1].pretty_print()