from typing import Annotated

from langchain.chat_models import init_chat_model
from langchain_tavily import TavilySearch
from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from dotenv import load_dotenv
import os
load_dotenv()
os.environ["ANTHROPIC_API_KEY"] = os.getenv("ANTHROPIC_API_KEY")
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")

class State(TypedDict):
    messages: Annotated[list, add_messages]

graph_builder = StateGraph(State)

llm = init_chat_model("anthropic:claude-3-5-sonnet-latest")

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
graph_builder.set_entry_point("chatbot")
memory = InMemorySaver() #only save messages during the runtime
graph = graph_builder.compile(checkpointer=memory)

# 대화 테스트를 위한 config 설정
config = {"configurable": {"thread_id": "1"}}

# 첫 번째 대화 테스트
user_input = "안녕하세요! 제 이름은 김철수입니다."

print("첫 번째 대화:")
events = graph.stream(
    {"messages": [{"role": "user", "content": user_input}]},
    config,
    stream_mode="values",
)
for event in events:
    event["messages"][-1].pretty_print()

print("\n" + "="*50 + "\n")

# 두 번째 대화 테스트 (이름 기억하는지 확인)
user_input = "제 이름을 기억하시나요?"

print("두 번째 대화:")
events = graph.stream(
    {"messages": [{"role": "user", "content": user_input}]},
    config,
    stream_mode="values",
)
for event in events:
    event["messages"][-1].pretty_print()

print("\n" + "="*50 + "\n")

# 다른 thread_id로 테스트 (메모리가 분리되는지 확인)
print("다른 스레드에서 동일한 질문:")
events = graph.stream(
    {"messages": [{"role": "user", "content": user_input}]},
    {"configurable": {"thread_id": "2"}},
    stream_mode="values",
)
for event in events:
    event["messages"][-1].pretty_print()

print("\n" + "="*50 + "\n")

# 상태 검사
print("현재 스레드 1의 상태:")
snapshot = graph.get_state(config)
print(f"전체 상태: {snapshot}")
print(f"메시지 수: {len(snapshot.values['messages'])}")
print(f"다음 노드: {snapshot.next}")
print(f"스레드 ID: {snapshot.config['configurable']['thread_id']}")