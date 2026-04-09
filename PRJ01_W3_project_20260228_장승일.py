"""
RAG 기반 질의응답 시스템
- FAQ 텍스트 파일에서 질문-답변 쌍을 추출
- 각 QA 쌍에 키워드와 요약을 추가하여 벡터 저장소에 저장
- 사용자 질문에 대해 관련 문서를 검색하고 에이전트로 답변 생성
"""

# ============================================================================
# 1. 환경 설정 및 라이브러리 임포트
# ============================================================================

# .env 파일에서 환경 변수 로드 (API 키 등)
from dotenv import load_dotenv
load_dotenv()

import os
from glob import glob
from pprint import pprint  # 데이터 구조를 보기 좋게 출력
import json  # JSON 파일 읽기/쓰기

# Gradio: 웹 인터페이스 생성 라이브러리
import gradio as gr

# LangChain 핵심 라이브러리
from langchain_core.language_models import BaseChatModel  # LLM 기본 클래스
from langchain_core.vectorstores import VectorStoreRetriever  # 벡터 검색기
from langchain_core.output_parsers import StrOutputParser  # 문자열 출력 파서
from langchain_core.prompts import ChatPromptTemplate  # 프롬프트 템플릿
from langchain_openai import ChatOpenAI  # OpenAI 모델
from typing import List, Optional, Generator  # 타입 힌팅
from dataclasses import dataclass  # 데이터 클래스 데코레이터
from langchain_community.document_loaders import TextLoader  # 텍스트 파일 로더

# ============================================================================
# 2. FAQ 텍스트 파일 로드
# ============================================================================

# FAQ 텍스트 파일 경로 설정
faq_text_file = "data/kimetsu_demon_slayer_q50.txt"

# TextLoader를 사용하여 텍스트 파일을 로드
# load() 메서드는 Document 객체 리스트를 반환
loader = TextLoader(faq_text_file)
docs = loader.load()  # 파일 내용을 Document 객체로 변환

# 로드된 문서 개수 확인 (일반적으로 1개 - 파일 전체가 하나의 Document)
len(docs)

# ============================================================================
# 3. LLM 모델 설정
# ============================================================================

from langchain_openai import ChatOpenAI

# LLM 모델 초기화
# - model: 사용할 OpenAI 모델 이름
# - temperature: 답변의 창의성/일관성 조절 (0.0에 가까울수록 일관적)
# - top_p: 토큰 선택 시 확률 임계값 (0.9 = 상위 90% 확률의 토큰만 고려)
llm = ChatOpenAI(
    model='gpt-4.1-mini',      # 사용할 모델: GPT-4.1 미니 버전
    temperature=0.1,            # 낮은 값: 일관된 답변 생성 (0.0~2.0 범위)
    top_p=0.9,                  # 토큰 샘플링 확률 임계값 (0.0~1.0 범위)
)

# ============================================================================
# 4. QA 쌍 추출 함수
# ============================================================================

import re  # 정규표현식 사용

def extract_qa_pairs(text):
    """
    텍스트 파일에서 질문(Q)과 답변(A) 쌍을 추출하는 함수
    
    입력: 
        text (str): Q1 질문... A 답변... 형식의 텍스트
    
    출력:
        list: [{'number': 1, 'question': '질문', 'answer': '답변'}, ...] 형식의 리스트
    
    동작 방식:
        1. 텍스트를 줄 단위로 분리
        2. 'Q숫자' 패턴으로 질문 시작 감지
        3. 'A' 또는 빈 줄로 답변 시작 감지
        4. 질문과 답변을 쌍으로 묶어서 반환
    """
    # 추출된 QA 쌍을 저장할 리스트
    qa_pairs = []
    
    # 텍스트를 줄 단위로 분리하고 각 줄의 앞뒤 공백 제거
    lines = [line.strip() for line in text.split('\n')]
    
    # 현재 처리 중인 질문과 답변을 추적하는 변수들
    current_question = None      # 현재 질문 텍스트
    current_answer = []          # 현재 답변을 저장하는 리스트 (여러 줄일 수 있음)
    current_number = None        # 현재 질문 번호
    in_answer = False            # 현재 답변을 읽고 있는지 여부
    
    # 각 줄을 순회하면서 질문과 답변 추출
    for i, line in enumerate(lines):
        # 빈 줄 처리: 답변 중이고 다음 줄이 질문이면 현재 QA 쌍 저장
        if not line:
            if in_answer and current_answer and i + 1 < len(lines) and lines[i + 1].startswith('Q'):
                # 다음 질문이 시작되기 전 빈 줄이면 현재 QA 쌍을 리스트에 저장
                qa_pairs.append({
                    'number': current_number,
                    'question': current_question,
                    'answer': ' '.join(current_answer).strip()  # 여러 줄을 하나의 문자열로 합침
                })
                in_answer = False
                current_answer = []
            continue  # 빈 줄은 건너뛰기
            
        # 새로운 질문 확인: 'Q숫자 질문내용' 패턴 매칭
        # 예: "Q1 주인공은 누구인가?" -> group(1)='1', group(2)='주인공은 누구인가?'
        q_match = re.match(r'Q(\d+)\s+(.*)', line)
        if q_match:
            # 이전 QA 쌍이 있으면 먼저 저장 (새 질문 시작 전에)
            if current_question is not None and current_answer:
                qa_pairs.append({
                    'number': current_number,
                    'question': current_question,
                    'answer': ' '.join(current_answer).strip()
                })
            
            # 새로운 질문 시작: 정규식에서 추출한 번호와 질문 내용 저장
            current_number = int(q_match.group(1))  # 질문 번호 (정수로 변환)
            current_question = q_match.group(2).strip().rstrip('?') + '?'  # 질문 마크 정규화 (항상 '?'로 끝나도록)
            current_answer = []  # 답변 리스트 초기화
            in_answer = False    # 아직 답변 시작 안 함
            
        # 답변 시작 확인: 'A '로 시작하거나 질문이 있는데 아직 답변이 없으면 답변 시작
        elif line.startswith('A ') or (current_question and not current_answer and line):
            in_answer = True  # 답변 읽기 시작
            current_answer.append(line.lstrip('A '))  # 'A ' 제거 후 답변에 추가
            
        # 기존 답변에 내용 추가: 질문이 있고 답변 중이거나, 질문이 아닌 줄이면 답변에 추가
        elif current_question is not None and (in_answer or not line.startswith('Q')):
            if in_answer or (current_answer and not line.startswith('Q')):
                current_answer.append(line)  # 답변의 다음 줄 추가
    
    # 마지막 QA 쌍 처리: 파일 끝에 도달했을 때 마지막 질문-답변 쌍 저장
    if current_question is not None and current_answer:
        qa_pairs.append({
            'number': current_number,
            'question': current_question,
            'answer': ' '.join(current_answer).strip()
        })
    
    # 번호 순서대로 정렬: 질문 번호를 기준으로 오름차순 정렬
    qa_pairs.sort(key=lambda x: x['number'])
    
    return qa_pairs

# ============================================================================
# 5. QA 쌍 추출 실행
# ============================================================================

# 로드된 문서의 첫 번째 문서(전체 텍스트)에서 QA 쌍 추출
qa_pairs = extract_qa_pairs(docs[0].page_content) 

# 추출 결과 확인
print(f"추출된 QA 쌍 개수: {len(qa_pairs)}")
print(f"추출된 첫번째 QA: \n{qa_pairs[0]}")

# ============================================================================
# 6. 키워드 및 요약 추출을 위한 구조화된 출력 설정
# ============================================================================

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field  # Pydantic: 데이터 검증 및 구조화
from typing import List

# LLM이 반환할 구조화된 출력 형식 정의
# BaseModel을 상속받아 키워드와 요약을 포함하는 데이터 클래스 생성
class KeywordOutput(BaseModel):
    keyword: str = Field(description="텍스트에서 추출한 가장 중요한 키워드(캐릭터, 주제 등))")
    summary: str = Field(description="텍스트의 간단한 요약")

# ============================================================================
# 7. 키워드 추출 프롬프트 템플릿 정의
# ============================================================================

# 프롬프트 템플릿 정의: 시스템 메시지와 사용자 메시지로 구성
prompt = ChatPromptTemplate.from_messages([
    # 시스템 메시지: LLM의 역할과 작업 지침 정의
    ("system", """당신은 텍스트 분석 전문가입니다. 
주어진 텍스트에서 중요한 키워드를 추출하고, 텍스트의 간단한 요약을 작성하는 것이 당신의 역할입니다.

## 추출 지침:
- 텍스트의 맥락을 고려하여 핵심 용어나 전문 용어를 추출합니다
- 주요 아이디어나 원리, 개념을 포함합니다
- 가장 중요한 키워드를 1개 추출합니다
- 요약은 1문장으로 간결하게 작성합니다

## 출력 형식:
- keyword: 가장 중요한 키워드 
- summary: 텍스트의 간단한 요약"""),
    
    # 사용자 메시지: 분석할 텍스트를 입력받는 부분
    ("user", "다음 텍스트를 분석해주세요:\n\n{input_text}")
])

# ============================================================================
# 8. 키워드 추출 체인 구성 (LCEL 사용)
# ============================================================================

# LLM에 구조화된 출력 형식(KeywordOutput)을 지정
# 이렇게 하면 LLM이 자동으로 JSON 형식으로 keyword와 summary를 반환함
llm_with_structure = llm.with_structured_output(KeywordOutput) 

# LCEL( LangChain Expression Language)로 체인 구성
# prompt | llm_with_structure: 프롬프트를 LLM에 전달하고 구조화된 출력을 받음
keyword_extractor = prompt | llm_with_structure

# ============================================================================
# 9. 키워드 추출 테스트 (주석 처리됨)
# ============================================================================

# 텍스트 추출 테스트: 첫 번째 QA 쌍으로 키워드 추출 기능 확인
# result = keyword_extractor.invoke(qa_pairs[0]['question']+qa_pairs[0]['answer'])
# print("키워드:", result.keyword)
# print("요약:", result.summary)

# ============================================================================
# 10. QA 쌍을 문서 객체로 변환하는 함수
# ============================================================================

from langchain_core.documents import Document  # LangChain 문서 객체
from pprint import pprint  # 데이터 구조를 보기 좋게 출력

def format_qa_pairs_with_summary(qa_pairs):
    """
    추출된 QA 쌍에 키워드와 요약을 추가하여 Document 객체로 변환하는 함수
    
    입력:
        qa_pairs (list): [{'number': 1, 'question': '...', 'answer': '...'}, ...] 형식의 리스트
    
    출력:
        list: Document 객체 리스트
            - page_content: 요약(summary)
            - metadata: question_id, question, answer, keyword
    
    동작 방식:
        1. 각 QA 쌍에 대해 LLM을 사용하여 키워드와 요약 추출
        2. 추출된 정보를 Document 객체로 변환
        3. 메타데이터에 원본 질문, 답변, 키워드 저장
    """
    processed_docs = []  # 변환된 문서 객체들을 저장할 리스트
    
    # 각 QA 쌍을 순회하면서 처리
    for pair in qa_pairs:
        # 키워드와 요약 추출: 질문과 답변을 합쳐서 LLM에 전달
        result = keyword_extractor.invoke(pair['question']+"\n\n"+pair['answer'])

        # Document 객체 생성
        # - page_content: 검색 시 사용될 텍스트 (요약)
        # - metadata: 추가 정보 (질문 번호, 원본 질문/답변, 키워드)
        doc = Document(
            page_content=result.summary,  # 요약을 검색 가능한 텍스트로 사용
            metadata={
                'question_id': int(pair['number']),  # 질문 번호
                'question': pair['question'],         # 원본 질문
                'answer': pair['answer'],            # 원본 답변
                'keyword': result.keyword,           # 추출된 키워드
            }
        )
        processed_docs.append(doc)  # 리스트에 추가

    return processed_docs

# ============================================================================
# 11. QA 쌍 포맷팅 실행 및 저장
# ============================================================================

# QA 쌍에 키워드와 요약을 추가하여 Document 객체로 변환
summary_formatted_docs = format_qa_pairs_with_summary(qa_pairs) 
print(f"포맷팅된 문서 개수: {len(summary_formatted_docs)}")

# 변환된 문서 확인: 첫 번째 문서의 내용과 메타데이터 출력
print(summary_formatted_docs[0].page_content)  # 요약 내용 출력
print("-" * 200)
# 문서 메타데이터 확인: 질문 번호, 질문, 답변, 키워드 등
pprint(summary_formatted_docs[0].metadata)

# ============================================================================
# 12. 포맷팅된 문서를 JSON 파일로 저장
# ============================================================================

# 저장할 파일 경로 설정
output_file = "data/kimetsu_demon_slayer_q50_summary.json"

# JSON 파일로 저장
# - encoding='utf-8-sig': 한글 인코딩 문제 방지
# - indent=2: JSON 파일을 읽기 쉽게 들여쓰기
# - ensure_ascii=False: 한글이 유니코드(\uXXXX)로 변환되지 않도록 설정
with open(output_file, 'w', encoding='utf-8-sig') as f:
    json.dump([doc.model_dump() for doc in summary_formatted_docs], f, indent=2, ensure_ascii=False)
print(f"포맷팅된 문서를 {output_file}에 저장했습니다.")

# ============================================================================
# 13. 저장된 문서 다시 로드
# ============================================================================

# 이전에 저장한 JSON 파일에서 문서를 다시 로드
from langchain_core.documents import Document

load_file = "data/kimetsu_demon_slayer_q50_summary.json"

# JSON 파일을 읽어서 Document 객체 리스트로 변환
with open(load_file, 'r', encoding='utf-8-sig') as f:
    summary_formatted_docs = [Document(**doc) for doc in json.load(f)]

# 로드된 문서 확인: 첫 번째 문서의 내용 출력
print(summary_formatted_docs[0].page_content)

# ============================================================================
# 14. 벡터 저장소 생성 및 문서 임베딩 저장
# ============================================================================

from langchain_chroma import Chroma  # Chroma 벡터 데이터베이스
from langchain_openai import OpenAIEmbeddings  # OpenAI 임베딩 모델

# 임베딩 모델 초기화: 텍스트를 벡터로 변환하는 모델
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# 문서 벡터 저장: Chroma 벡터 저장소 생성 및 문서 임베딩 저장
vector_store_summary = Chroma.from_documents(
    documents=summary_formatted_docs,           # 저장할 문서 리스트
    embedding=embeddings,                       # 사용할 임베딩 모델
    collection_name="db_kimetsu",              # 컬렉션 이름 (데이터베이스 내 테이블명)
    persist_directory="./chroma_db",            # 벡터 저장소를 저장할 디렉토리 경로
    collection_metadata = {'hnsw:space': 'cosine'},  # 유사도 계산 방식: cosine(코사인 유사도), l2(유클리드 거리), ip(내적)
)

# 현재 저장된 컬렉션 데이터 확인
print(vector_store_summary.get())  # 저장된 모든 문서와 메타데이터 출력
print("*"*100)
print(vector_store_summary._collection.count())  # 저장된 문서 개수 출력

# ============================================================================
# 15. 벡터 저장소 로드 (주석 처리됨 - 필요시 사용)
# ============================================================================

# 이미 생성된 벡터 저장소를 다시 로드할 때 사용하는 코드
# vector_store_summary = Chroma(
#     collection_name="db_kimetsu",
#     embedding_function=embeddings,
#     persist_directory="./chroma_db",
#     collection_metadata = {'hnsw:space': 'cosine'}, # l2, ip, cosine 중에서 선택 
# )

# ============================================================================
# 16. SQLite 기반 대화 기록 저장소 및 에이전트 설정
# ============================================================================

from langgraph.checkpoint.sqlite import SqliteSaver  # SQLite 기반 체크포인터 (대화 기록 저장)
from langchain.agents import create_agent  # LangGraph 에이전트 생성 함수

# SQLite 체크포인터 생성 및 에이전트 초기화
# 체크포인터: 대화 기록을 SQLite 데이터베이스에 저장하여 이전 대화를 기억할 수 있게 함
# with 블록을 사용하지 않고 전역 변수로 저장하여 데이터베이스 연결이 유지되도록 함
_sqlite_checkpointer_manager = SqliteSaver.from_conn_string("chat_history.db")  # 데이터베이스 파일 경로 지정
sqlite_checkpointer = _sqlite_checkpointer_manager.__enter__()  # 데이터베이스 연결 열기 (컨텍스트 매니저 진입)

# 에이전트 생성: LangGraph를 사용하여 대화형 AI 에이전트 생성
agent_sqlite = create_agent(
    model="gpt-4.1-nano",  # 사용할 LLM 모델
    tools=[],              # 사용할 도구 리스트 (현재는 없음)
    system_prompt="""다음 지침을 따라 질문에 답변해주세요:
1. 주어진 문서의 내용만을 기반으로 답변하세요.
2. 문서에 명확한 근거가 없는 내용은 "근거 없음"이라고 답변하세요.
3. 답변하기 어려운 질문은 "잘 모르겠습니다"라고 답변하세요.
4. 추측이나 일반적인 지식을 사용하지 마세요.""",  # 에이전트의 행동 지침
    checkpointer=sqlite_checkpointer,  # 대화 기록을 저장할 체크포인터
)

# 에이전트 설정: 대화 스레드 ID 지정 (같은 스레드 ID를 사용하면 대화 기록이 유지됨)
agent_config_sqlite = {"configurable": {"thread_id": "rag_qa_thread_1"}}



# ============================================================================
# 17. RAG 시스템 클래스 정의
# ============================================================================

# 검색 결과를 저장하는 데이터 클래스
@dataclass
class SearchResult:
    """
    문서 검색 결과를 저장하는 데이터 클래스
    
    속성:
        context (str): 검색된 문서들의 내용을 합친 텍스트
        source_documents (Optional[List]): 검색된 원본 Document 객체 리스트
    """
    context: str  # 검색된 문서들의 내용을 합친 텍스트
    source_documents: Optional[List]  # 검색된 원본 Document 객체 리스트 (없을 수 있음)

class RAGSystem:
    """
    RAG(Retrieval-Augmented Generation) 시스템 클래스
    
    기능:
        1. 사용자 질문에 대해 벡터 저장소에서 관련 문서 검색
        2. 검색된 문서의 관련성 평가
        3. 관련 문서를 컨텍스트로 사용하여 에이전트로 답변 생성
        4. Gradio 인터페이스와 연동하여 스트리밍 답변 제공
    """
    def __init__(
            self, 
            llm: BaseChatModel,              # 답변 생성용 LLM (현재는 사용 안 함)
            eval_llm: BaseChatModel,         # 문서 관련성 평가용 LLM
            retriever: VectorStoreRetriever, # 벡터 저장소 검색기
            agent=None,                      # LangGraph 에이전트 (답변 생성에 사용)
            agent_config=None                 # 에이전트 설정 (스레드 ID 등)
        ):
        """
        RAGSystem 초기화
        
        매개변수:
            llm: 답변 생성용 LLM (현재는 사용 안 함, 에이전트가 대신 사용)
            eval_llm: 문서 관련성 평가용 LLM
            retriever: 벡터 저장소에서 문서를 검색하는 검색기
            agent: LangGraph 에이전트 (None이면 에러 발생)
            agent_config: 에이전트 설정 딕셔너리 (스레드 ID 포함)
        """
        # 답변 생성용 LLM 설정 (현재는 사용 안 함)
        if not llm:
            self.llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
        else:
            self.llm = llm

        # 문서 관련성 평가용 LLM 설정
        if not eval_llm:
            self.eval_llm = ChatOpenAI(model="gpt-4.1", temperature=0)
        else:
            self.eval_llm = eval_llm

        # 벡터 저장소 검색기 설정 (필수)
        if not retriever:
            raise ValueError("검색기(retriever)가 필요합니다.")
        else:
            self.retriever = retriever
        
        # 에이전트 설정: 전달받은 에이전트와 설정을 저장
        self.agent = agent
        self.agent_config = agent_config
        
    def _format_docs(self, docs: List) -> str:
        """
        Document 객체 리스트를 하나의 문자열로 합치는 헬퍼 함수
        
        입력:
            docs (List): Document 객체 리스트
        
        출력:
            str: 각 문서의 page_content를 "\n\n"로 연결한 문자열
        """
        return "\n\n".join(doc.page_content for doc in docs)
    
    def _format_source_documents(self, docs: Optional[List]) -> str:
        """
        검색된 문서들을 사용자에게 보기 좋게 포맷팅하는 함수
        
        입력:
            docs (Optional[List]): Document 객체 리스트 (없을 수 있음)
        
        출력:
            str: 포맷팅된 문서 정보 문자열 (이모지와 함께 표시)
        
        포맷 예시:
            📚 참조 문서 1
            • ID: 1 | 키워드: 주인공
            • 내용: 요약 내용...
        """
        # 문서가 없으면 안내 메시지 반환
        if not docs:
            return "\n\nℹ️ 관련 문서를 찾을 수 없습니다."
        
        # 각 문서를 포맷팅하여 리스트에 저장
        formatted_docs = []
        for i, doc in enumerate(docs, 1):  # enumerate로 문서 번호 부여 (1부터 시작)
            # 문서의 메타데이터 가져오기 (없으면 빈 딕셔너리)
            metadata = doc.metadata if hasattr(doc, 'metadata') else {}
            source_info = []  # 문서 정보를 저장할 리스트
            
            # 메타데이터에서 정보 추출하여 source_info에 추가
            if 'question_id' in metadata:
                source_info.append(f"ID: {metadata['question_id']}")
            if 'keyword' in metadata:
                source_info.append(f"키워드: {metadata['keyword']}")
            if 'summary' in metadata:
                source_info.append(f"요약: {metadata['summary']}")
                
            # 문서 정보를 포맷팅하여 리스트에 추가
            formatted_docs.append(
                f"📚 참조 문서 {i}\n"
                f"• {' | '.join(source_info) if source_info else '출처 정보 없음'}\n"  # 정보가 있으면 '|'로 연결, 없으면 '출처 정보 없음'
                f"• 내용: {doc.page_content}"  # 문서의 실제 내용
            )
        
        # 모든 문서를 "\n\n"로 연결하여 반환
        return "\n\n" + "\n\n".join(formatted_docs)
    
    def _check_relevance(self, docs: List, question: str) -> List:
        """
        검색된 문서들이 질문과 관련이 있는지 평가하는 함수
        
        입력:
            docs (List): 평가할 Document 객체 리스트
            question (str): 사용자 질문
        
        출력:
            List: 관련성이 있다고 판단된 Document 객체 리스트
        
        동작 방식:
            1. 각 문서에 대해 LLM을 사용하여 관련성 평가
            2. LLM이 'Yes'로 답변한 문서만 필터링하여 반환
        """
        relevant_docs = []  # 관련 문서를 저장할 리스트

        # 문서가 없으면 빈 리스트 반환
        if not docs:
            return relevant_docs
            
        # 문서 관련성 평가를 위한 프롬프트 템플릿 정의
        prompt = ChatPromptTemplate.from_messages([
            # 시스템 메시지: 관련성 평가 기준 제시
            ("system", """주어진 컨텍스트가 질문에 답변하는데 필요한 정보를 포함하고 있는지 평가하세요.

        다음 기준 중 하나 이상을 충족할 경우 'Yes'로 답변하고, 모두 충족하지 못하면 'No'로 답변하세요:

        1. 컨텍스트가 질문에 답변하는데 필요한 정보를 직접적으로 포함하고 있는가?
        2. 컨텍스트의 정보로부터 답변에 필요한 내용을 논리적으로 추론할 수 있는가?

        'Yes' 또는 'No'로만 답변하세요."""),
            # 사용자 메시지: 평가할 컨텍스트와 질문 전달
            ("human", """[컨텍스트]
        {context}

        [질문]
        {question}""")
        ])
        
        # LCEL로 체인 구성: 프롬프트 -> LLM -> 문자열 파서
        chain = prompt | self.eval_llm | StrOutputParser()

        # 각 문서에 대해 관련성 평가 수행
        for doc in docs:
            # LLM을 사용하여 문서와 질문의 관련성 평가
            result = chain.invoke({
                "context": doc.page_content,  # 문서 내용
                "question": question           # 사용자 질문
            }).lower()  # 소문자로 변환하여 'yes'/'no' 확인

            # 평가 결과 출력 (디버깅용)
            print(f"문서 {doc.metadata['question_id']} 관련성 확인 결과: {result}")
            print(f"문서 {doc.metadata['question_id']} 내용:")
            print(doc.page_content)
            print("-" * 50)

            # 'yes'가 포함되어 있으면 관련 문서로 판단하여 리스트에 추가
            if "yes" in result:
                relevant_docs.append(doc)
            
        return relevant_docs
    
    def search_documents(self, question: str) -> SearchResult:
        """
        사용자 질문에 대해 관련 문서를 검색하는 함수
        
        입력:
            question (str): 사용자 질문
        
        출력:
            SearchResult: 검색 결과 (컨텍스트 텍스트와 원본 문서 리스트)
        
        동작 방식:
            1. 벡터 저장소에서 질문과 유사한 문서 검색
            2. 검색된 문서들의 관련성 평가
            3. 관련 문서들을 하나의 텍스트로 합쳐서 반환
        """
        try:
            # 1. 벡터 저장소에서 질문과 유사한 문서 검색
            docs = self.retriever.invoke(question)
            print(f"검색된 문서 개수: {len(docs)}")
            
            # 2. 검색된 문서들의 관련성 평가 (LLM 사용)
            relevant_docs = self._check_relevance(docs, question) 
            print(f"관련 문서 개수: {len(relevant_docs)}")
            
            # 3. 관련 문서가 있으면 텍스트로 합치고, 없으면 안내 메시지 반환
            return SearchResult(
                context=self._format_docs(relevant_docs) if relevant_docs else "관련 문서를 찾을 수 없습니다.",
                source_documents=relevant_docs,  # 원본 Document 객체 리스트
            )
        except Exception as e:
            # 오류 발생 시 에러 메시지와 함께 빈 결과 반환
            print(f"문서 검색 중 오류 발생: {e}")
            return SearchResult(
                context="문서 검색 중 오류가 발생했습니다.",
                source_documents=None,
            )
    
    def generate_answer(self, message: str, history: List) -> Generator[str, None, None]:
            """
            Gradio 스트리밍 출력을 위한 제너레이터 함수 (에이전트만 사용)
            
            입력:
                message (str): 사용자 질문
                history (List): 이전 대화 기록 (현재는 사용 안 함)
            
            출력:
                Generator[str, None, None]: 답변 텍스트를 점진적으로 생성하는 제너레이터
            
            동작 방식:
                1. 문서 검색: 질문과 관련된 문서 검색
                2. 컨텍스트 구성: 검색된 문서를 에이전트에 전달할 메시지로 구성
                3. 에이전트 실행: LangGraph 에이전트를 사용하여 스트리밍 답변 생성
                4. 참조 문서 추가: 답변 끝에 참조한 문서 정보 추가
            """
            
            # 1. 문서 검색: 질문과 관련된 문서를 벡터 저장소에서 검색
            search_result = self.search_documents(message)
            
            # 검색된 문서가 있으면 컨텍스트로 포함, 없으면 질문만 전달
            if search_result.source_documents:
                # 검색된 문서를 포함한 컨텍스트 메시지 구성
                context_message = f"""다음 문서 내용을 참고하여 질문에 답변해주세요:

                                    문서 내용:
                                    {search_result.context}

                                    질문: {message}"""
            else:
                # 문서가 없으면 질문만 전달
                context_message = message
            
            full_answer = ""  # 완성된 답변을 저장할 변수
            try:
                # 2. 에이전트 스트리밍 실행: LangGraph 에이전트로 답변 생성
                for chunk in self.agent.stream(
                    {"messages": [{"role": "user", "content": context_message}]},  # 사용자 메시지 전달
                    config=self.agent_config  # 에이전트 설정 (스레드 ID 등)
                ):
                    # 에이전트 스트리밍 응답 처리
                    if isinstance(chunk, dict):
                        # 메시지가 포함된 경우: 마지막 메시지의 content 추출
                        if "messages" in chunk and chunk["messages"]:
                            last_msg = chunk["messages"][-1]  # 마지막 메시지 가져오기
                            if hasattr(last_msg, 'content'):  # content 속성이 있는지 확인
                                content = last_msg.content  # 메시지 내용 추출
                                # 내용이 있고 이전 답변과 다르면 업데이트하고 반환
                                if content and content != full_answer:
                                    full_answer = content
                                    yield full_answer  # Gradio에 점진적으로 전달
                    elif isinstance(chunk, str):
                        # 문자열 청크인 경우: 누적하여 반환
                        full_answer += chunk
                        yield full_answer
                
                # 3. 참조 문서가 있으면 답변 끝에 추가
                if search_result.source_documents:
                    sources = self._format_source_documents(search_result.source_documents)
                    final_response = f"{full_answer}\n\n---\n{sources}"  # 구분선과 함께 참조 문서 추가
                    yield final_response
                else:
                    # 참조 문서가 없으면 답변만 반환
                    yield full_answer
                    
            except Exception as e:
                # 오류 발생 시 에러 메시지 반환
                yield f"에이전트 실행 중 오류가 발생했습니다: {str(e)}" 
                        
            # # 2. 프롬프트 템플릿 설정
            # prompt = ChatPromptTemplate.from_messages([
            #     ("system", """다음 지침을 따라 질문에 답변해주세요:
            #     1. 주어진 문서의 내용만을 기반으로 답변하세요.
            #     2. 문서에 명확한 근거가 없는 내용은 "근거 없음"이라고 답변하세요.
            #     3. 답변하기 어려운 질문은 "잘 모르겠습니다"라고 답변하세요.
            #     4. 추측이나 일반적인 지식을 사용하지 마세요."""),
            #     ("human", "문서들:\n{context}\n\n질문: {question}")
            # ])
            
            # # 3. RAG Chain 구성
            # chain = prompt | self.llm | StrOutputParser()
            
            # full_answer = ""
            # try:
            #     # 4. 스트리밍 실행 (chain.stream 사용)
            #     for chunk in chain.stream({
            #         "context": search_result.context,
            #         "question": message
            #     }):
            #         full_answer += chunk
            #         # 현재까지 생성된 텍스트를 Gradio UI에 즉시 반영
            #         yield full_answer
                
            #     # 5. 답변 생성이 완료된 후 참조 문서 추가
            #     sources = self._format_source_documents(search_result.source_documents)
            #     final_response = f"{full_answer}\n\n---\n{sources}"
            #     yield final_response
                
            # except Exception as e:
            #     yield f"답변 생성 중 오류가 발생했습니다: {str(e)}"

# ============================================================================
# 18. RAG 시스템 인스턴스 생성 및 Gradio 인터페이스 설정
# ============================================================================

# RAG 시스템 인스턴스 생성
rag_system = RAGSystem(
    llm=ChatOpenAI(model="gpt-4.1-nano", temperature=0),   # 답변 생성용 LLM (현재 사용 안 함)
    eval_llm=ChatOpenAI(model="gpt-4.1-mini", temperature=0),  # 문서 관련성 평가용 LLM
    retriever=vector_store_summary.as_retriever(search_kwargs={"k": 3}),  # 벡터 저장소 검색기 (상위 3개 문서 검색)
    agent=agent_sqlite,  # 전역에서 생성한 LangGraph 에이전트 전달
    agent_config=agent_config_sqlite  # 에이전트 설정 전달 (스레드 ID 포함)
)

# Gradio 채팅 인터페이스 생성
demo = gr.ChatInterface(
    fn=rag_system.generate_answer,  # 사용자 질문에 답변을 생성하는 함수
    title="RAG 귀멸의 칼날 조회 시스템",  # 웹 인터페이스 제목
    description="""
    질문을 입력하면 관련 문서를 검색하여 답변을 생성합니다.
    모든 답변에는 참조한 문서의 출처가 표시됩니다.
    """,  # 웹 인터페이스 설명
    examples=[
        ["귀멸의 칼날의 주인공은 누구인가?"],  # 예시 질문 1
        ["오니란 무엇인가?"],                  # 예시 질문 2
        ["귀살대란 무엇인가?"],                # 예시 질문 3
    ],  # 사용자가 클릭할 수 있는 예시 질문 리스트
)

# ============================================================================
# 19. 웹 인터페이스 실행
# ============================================================================

# 데모 실행: 웹 브라우저에서 접속할 수 있는 URL이 생성됨
demo.launch()