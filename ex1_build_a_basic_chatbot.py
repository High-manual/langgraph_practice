# 필요한 라이브러리 및 모듈 import
from typing import Annotated
from langchain.chat_models import init_chat_model
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
import os

# 환경변수 파일(.env)에서 API 키 로드
load_dotenv()
os.environ["ANTHROPIC_API_KEY"] = os.getenv("ANTHROPIC_API_KEY")

# 챗봇의 상태를 정의하는 클래스 (대화 메시지 리스트를 저장)
class State(TypedDict):
    messages: Annotated[list, add_messages]  # 메시지 리스트 (자동으로 새 메시지 추가)

# LangGraph 상태 그래프 빌더 생성
graph_builder = StateGraph(State)

# Claude 3.5 Sonnet 모델 초기화
llm = init_chat_model("anthropic:claude-3-5-sonnet-latest")

# 챗봇 노드 함수 - 사용자 메시지를 받아 AI 응답 생성
def chatbot(state: State):
    return {"messages": [llm.invoke(state["messages"])]}

# 그래프에 챗봇 노드 추가
graph_builder.add_node("chatbot", chatbot)

# 그래프 연결 설정: START → chatbot → END
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

# 그래프 컴파일 (실행 가능한 형태로 변환)
graph = graph_builder.compile()

# 사용자 입력을 그래프에 전달하고 AI 응답을 스트리밍으로 출력
def stream_graph_updates(user_input: str):
    for event in graph.stream({"messages": [{"role": "user", "content": user_input}]}):
        for value in event.values():
            print("Assistant:", value["messages"][-1].content)

# 메인 실행 루프 - 사용자와의 대화 처리
while True:
    try:
        user_input = input("User: ")
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break
        # 사용자 입력을 챗봇에 전달
        stream_graph_updates(user_input)
    except:
        user_input = "What do you know about LangGraph?"
        print("User: " + user_input)
        stream_graph_updates(user_input)
        break