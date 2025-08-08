# RAG (Retrieval-Augmented Generation) 시스템 구현을 위한 라이브러리 import
import os
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI  # OpenAI 임베딩 및 LLM
from langchain_core.tools import tool
from langchain_community.document_loaders import HuggingFaceDatasetLoader  # 데이터셋 로더
from langchain_text_splitters import RecursiveCharacterTextSplitter  # 문서 분할
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph import StateGraph, START
from langchain_qdrant import QdrantVectorStore  # 벡터 데이터베이스

# RAG 시스템을 위한 환경 변수 설정
load_dotenv()
qdrant_key = os.getenv("QDRANT_KEY")    # Qdrant 벡터DB API 키
qdrant_url = os.getenv("QDRANT_URL")    # Qdrant 서버 URL
openai_key = os.getenv("OPENAI_API_KEY")  # OpenAI API 키

# === RAG 데이터 준비 단계 ===

# 긴 문서를 검색 가능한 청크로 분할하는 전처리 함수
def preprocess_dataset(docs_list):
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=700,         # 각 청크 최대 700 토큰
        chunk_overlap=50,       # 청크 간 50 토큰 겹침 (맥락 보존)
        disallowed_special=()   # 특수 토큰 허용
    )
    return text_splitter.split_documents(docs_list)

# HuggingFace 데이터셋에서 문서 로드 (2개의 서로 다른 문서 컬렉션)
hugging_face_doc = HuggingFaceDatasetLoader("m-ric/huggingface_doc", "text")
transformers_doc = HuggingFaceDatasetLoader("m-ric/transformers_documentation_en", "text")

# 각 데이터셋을 로드하고 검색 가능한 청크로 분할 (테스트용으로 50개만)
hf_splits = preprocess_dataset(hugging_face_doc.load()[:50])
transformer_splits = preprocess_dataset(transformers_doc.load()[:50])

# LangGraph 상태 정의
class State(TypedDict):
    messages: Annotated[list, add_messages]

# === 벡터 데이터베이스 및 리트리버 생성 ===

# 문서 청크들을 Qdrant 벡터DB에 저장하고 리트리버를 생성하는 함수
def create_retriever(collection_name, doc_splits):
    vectorstore = QdrantVectorStore.from_documents(
        doc_splits,                                      # 분할된 문서 청크들
        OpenAIEmbeddings(model="text-embedding-3-small"), # 텍스트를 벡터로 변환
        url=qdrant_url,                                  # Qdrant 서버 주소
        api_key=qdrant_key,                              # Qdrant API 키
        collection_name=collection_name,                 # 컬렉션 이름 (테이블과 유사)
    )
    return vectorstore.as_retriever()  # 검색 가능한 리트리버 반환

# 각 문서 컬렉션에 대해 별도의 리트리버 생성 (AI가 선택적으로 사용)
hf_retriever = create_retriever("hugging_face_docs", hf_splits)
transformer_retriever = create_retriever("transformer_docs", transformer_splits)

# === AI가 사용할 검색 도구들 정의 ===

# HuggingFace 문서 검색 도구 (AI가 필요시 자동으로 선택)
@tool
def retriever_hugging_face_documentation(query: str):
    """Hugging Face 문서에서 정보를 검색합니다. Python 예제 포함."""
    return hf_retriever.invoke(query)  # 사용자 질의와 유사한 문서 청크 반환

# Transformers 라이브러리 문서 검색 도구
@tool
def retriever_transformer(query: str):
    """Transformers 라이브러리 문서에서 검색합니다."""
    return transformer_retriever.invoke(query)  # 관련 문서 청크 반환

# AI가 선택할 수 있는 검색 도구 목록 (Agentic RAG의 핵심)
tools = [retriever_hugging_face_documentation, retriever_transformer]

# LLM과 도구 연결
llm = ChatOpenAI(model="gpt-4o", temperature=0)
llm_with_tools = llm.bind_tools(tools)

def chatbot(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

# LangGraph 그래프 구성
graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot)
tool_node = ToolNode(tools=tools)
graph_builder.add_node("tools", tool_node)
graph_builder.add_conditional_edges("chatbot", tools_condition)
graph_builder.add_edge("tools", "chatbot")
graph_builder.add_edge(START, "chatbot")

graph = graph_builder.compile()

# === Agentic RAG 시스템 테스트 ===

# 서로 다른 문서 컬렉션을 필요로 하는 테스트 질문들
questions = [
    "hugging face 문서에서 pipeline 사용하는 예제를 알려줘.",      # HuggingFace 문서 검색 필요
    "Transformers 라이브러리에서 multilingual 모델이 있나요?"     # Transformers 문서 검색 필요
]

# 각 질문에 대해 AI가 적절한 검색 도구를 선택해서 답변
for question in questions:
    print(f"\n질문: {question}")
    print("-" * 50)
    
    # Agentic RAG 실행: AI가 질문 분석 → 적절한 도구 선택 → 검색 → 답변 생성
    result = graph.invoke({"messages": [{"role": "user", "content": question}]})
    
    # 검색 기반 최종 답변 출력
    final_message = result["messages"][-1]
    print(f"답변: {final_message.content}")
    print("=" * 80)
