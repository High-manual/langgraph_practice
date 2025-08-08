from typing import Annotated
from langchain.chat_models import init_chat_model
from langchain_tavily import TavilySearch
from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict
from langgraph.checkpoint.memory import InMemorySaver  # 메모리 저장을 위한 체크포인터
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from dotenv import load_dotenv
import os
load_dotenv()
os.environ["ANTHROPIC_API_KEY"] = os.getenv("ANTHROPIC_API_KEY")
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")

# 챗봇의 상태를 정의하는 클래스 (대화 메시지 리스트를 저장)
class State(TypedDict):
    messages: Annotated[list, add_messages]  # 메시지 리스트 (자동으로 새 메시지 추가)

# LangGraph 상태 그래프 빌더 생성
graph_builder = StateGraph(State)

# Claude 3.5 Sonnet 모델 초기화
llm = init_chat_model("anthropic:claude-3-5-sonnet-latest")

# 웹 검색 도구 설정 (최대 2개 결과 반환)
tool = TavilySearch(max_results=2)
tools = [tool]
# LLM에 도구 기능을 바인딩 (AI가 필요시 웹 검색을 사용할 수 있게 함)
llm_with_tools = llm.bind_tools(tools)

# 챗봇 노드 함수 - 도구 기능이 포함된 AI 응답 생성
def chatbot(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

# 그래프에 챗봇 노드 추가
graph_builder.add_node("chatbot", chatbot)

# 도구 실행을 위한 미리 구축된 노드 생성 (웹 검색 실행)
tool_node = ToolNode(tools=[tool])
graph_builder.add_node("tools", tool_node)

# 조건부 엣지 설정: AI가 도구 사용이 필요하다고 판단하면 tools 노드로 이동
graph_builder.add_conditional_edges(
    "chatbot",
    tools_condition,
)

# 도구 실행 후 다시 챗봇으로 돌아가는 연결
graph_builder.add_edge("tools", "chatbot")
# 시작점을 챗봇으로 설정
graph_builder.set_entry_point("chatbot")

# 메모리 기능 추가: 런타임 동안 대화 내용을 기억
memory = InMemorySaver()  # 메모리에만 저장 (프로그램 종료시 삭제)
# 메모리 체크포인터와 함께 그래프 컴파일
graph = graph_builder.compile(checkpointer=memory)

# 대화 테스트를 위한 config 설정
config = {"configurable": {"thread_id": "1"}}

# 첫 번째 대화 테스트
user_input = "안녕하세요! 제 이름은 김철수입니다."

print("첫 번째 대화:")
events = graph.stream(
    {"messages": [{"role": "user", "content": user_input}]},
    config,  # 스레드 ID "1"을 사용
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
    config,  # 동일한 스레드 ID "1" 사용 → 이전 대화 기억
    stream_mode="values",
)
for event in events:
    event["messages"][-1].pretty_print()

print("\n" + "="*50 + "\n")

# 세 번째 테스트 - 다른 스레드에서 동일한 질문 (메모리 분리 확인)
print("다른 스레드에서 동일한 질문:")
events = graph.stream(
    {"messages": [{"role": "user", "content": user_input}]},
    {"configurable": {"thread_id": "2"}},  # 새로운 스레드 ID → 이전 대화 모름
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