# 필요한 라이브러리 및 모듈 import
from typing import Annotated
from langchain.chat_models import init_chat_model
from langchain_tavily import TavilySearch
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition  # 미리 구축된 도구 노드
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
    tools_condition,  # 도구 사용 필요 여부를 판단하는 조건
)

# 도구 실행 후 다시 챗봇으로 돌아가는 연결
graph_builder.add_edge("tools", "chatbot")
# 시작점에서 챗봇으로 연결
graph_builder.add_edge(START, "chatbot")

# 그래프 컴파일 (실행 가능한 형태로 변환)
graph = graph_builder.compile()

def stream_graph_updates(user_input: str):
    for event in graph.stream({"messages": [{"role": "user", "content": user_input}]}):
        for value in event.values():
            print("Assistant:", value["messages"][-1].content)

# 메인 실행 루프 - 사용자와의 대화 처리 (도구 사용 포함)
while True:
    try:
        user_input = input("User: ")
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        # 사용자 입력을 챗봇에 전달 (필요시 웹 검색 도구 자동 사용)
        stream_graph_updates(user_input)
    except:
        # fallback if input() is not available
        user_input = "What do you know about LangGraph?"
        print("User: " + user_input)
        stream_graph_updates(user_input)
        break