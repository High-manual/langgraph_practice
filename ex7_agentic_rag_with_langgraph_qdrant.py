import os
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.tools import tool
from langchain_community.document_loaders import HuggingFaceDatasetLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph import StateGraph, START
from langchain_qdrant import QdrantVectorStore

# 환경 변수 로딩
load_dotenv()
qdrant_key = os.getenv("QDRANT_KEY")
qdrant_url = os.getenv("QDRANT_URL")
openai_key = os.getenv("OPENAI_API_KEY")

# 문서 전처리 함수
def preprocess_dataset(docs_list):
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=700, chunk_overlap=50, disallowed_special=()
    )
    return text_splitter.split_documents(docs_list)

# 데이터 로드 및 분할
hugging_face_doc = HuggingFaceDatasetLoader("m-ric/huggingface_doc", "text")
transformers_doc = HuggingFaceDatasetLoader("m-ric/transformers_documentation_en", "text")

hf_splits = preprocess_dataset(hugging_face_doc.load()[:50])
transformer_splits = preprocess_dataset(transformers_doc.load()[:50])

# LangGraph 상태 정의
class State(TypedDict):
    messages: Annotated[list, add_messages]

# Qdrant 리트리버 생성 함수
def create_retriever(collection_name, doc_splits):
    vectorstore = QdrantVectorStore.from_documents(
        doc_splits,
        OpenAIEmbeddings(model="text-embedding-3-small"),
        url=qdrant_url,
        api_key=qdrant_key,
        collection_name=collection_name,
    )
    return vectorstore.as_retriever()

# 리트리버 생성
hf_retriever = create_retriever("hugging_face_docs", hf_splits)
transformer_retriever = create_retriever("transformer_docs", transformer_splits)

# 각각의 Tool 생성
@tool
def retriever_hugging_face_documentation(query: str):
    """Hugging Face 문서에서 정보를 검색합니다. Python 예제 포함."""
    return hf_retriever.invoke(query)

@tool
def retriever_transformer(query: str):
    """Transformers 라이브러리 문서에서 검색합니다."""
    return transformer_retriever.invoke(query)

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

# 예시 질문들
questions = [
    "hugging face 문서에서 pipeline 사용하는 예제를 알려줘.",
    "Transformers 라이브러리에서 multilingual 모델이 있나요?"
]

# 각 질문에 대해 답변 받기
for question in questions:
    print(f"\n질문: {question}")
    print("-" * 50)
    
    # 그래프 실행하여 답변 받기
    result = graph.invoke({"messages": [{"role": "user", "content": question}]})
    
    # 최종 답변 출력
    final_message = result["messages"][-1]
    print(f"답변: {final_message.content}")
    print("=" * 80)
