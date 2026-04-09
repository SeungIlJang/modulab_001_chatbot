import os
import warnings
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.utils.math import cosine_similarity
import uuid
import faiss 
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
import gradio as gr
from typing import Iterator

load_dotenv()
# Tokenizers 병렬 처리 경고 억제
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# 경고 억제 (선택사항)
warnings.filterwarnings('ignore', category=UserWarning)


# PDF 로더 초기화
pdf_loader = PyPDFLoader('./data/kimetsu_rag_demon_slayer_extended.pdf')
# 동기 로딩
pdf_docs = pdf_loader.load()
print(f'PDF 문서 개수: {len(pdf_docs)}')

# Hugging Face의 임베딩 모델 생성
# BAAI/bge-m3는 BAAI(베이징 인공 지능 연구소)에서 개발한 다국어(Multilingual) 문장 임베딩 모델로,
# 하나의 모델로 다양한 언어 문장의 의미(semantic)를 고차원 벡터로 변환해줍니다.
# 특히 검색, 유사도 비교, 정보 검색(Retrieval), RAG 등에서 활용도가 높으며
# 다양한 길이의 쿼리/문서/키워드/질문-답변 등 다양한 텍스트 유형에서도 견고한 성능을 보입니다.
# (https://huggingface.co/BAAI/bge-m3 참고)
embeddings_huggingface = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")

# 토크나이저 직접 접근
# 'tokenizer'는 영어, 한국어 등 여러 언어의 문장을 인공지능이 이해할 수 있는 숫자들의 나열(토큰)로 바꿔주는 도구입니다.
# 여기서는 HuggingFace 임베딩 모델(embeddings_huggingface) 안에 포함된 토크나이저(tokenizer)를 직접 꺼내서 사용합니다.
# 토크나이저를 꺼내올 때는 embeddings_huggingface._client.tokenizer 와 같이 접근합니다.
tokenizer = embeddings_huggingface._client.tokenizer

# 토큰 수를 계산하는 함수
def count_tokens(text):
    # 입력된 텍스트를 토크나이저로 토큰화해서 'input_ids'를 얻습니다.
    # 'input_ids'는 문장을 모델이 이해할 수 있는 숫자 토큰(id)들의 리스트입니다.
    # 즉, 텍스트를 잘게 쪼개서 각각 고유한 숫자(id)로 바꿔주는 것입니다.
    # 이 리스트의 길이를 세면 해당 텍스트를 토큰화했을 때 몇 개의 토큰이 나오는지 알 수 있습니다.
    return len(tokenizer(text)['input_ids'])

# 텍스트 분할기 생성
# 아래는 문서를 일정한 크기로 쉽게 나누기 위한 설정입니다.
# - chunk_size: 한 번에 얼마나 큰 덩어리(청크)로 자를지 정합니다. (여기선 500 토큰)
# - chunk_overlap: 덩어리들이 겹치도록 일부 내용을 반복해서 포함시킵니다. (여기선 100토큰만큼 겹칩니다)
# - length_function: 텍스트를 자를 때 '글자 수' 대신 '토큰 수'로 자를 수 있게 해줍니다.
# - separators: 문서를 자를 때 우선적으로 줄바꿈('\n\n', '\n') 같은 기호를 기준으로 잘라서, 최대한 자연스럽게 나누게 합니다.
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,                      
    chunk_overlap=100,           
    length_function=count_tokens, # 토큰 수를 기준으로 분할
    separators=["\n\n", "\n",],   # 먼저 두 줄바꿈, 그다음 한 줄바꿈에서 자름
)

# 텍스트 분할
chunks = text_splitter.split_documents(pdf_docs)
print(f"생성된 텍스트 청크 수: {len(chunks)}")
print(f"각 청크의 길이: {list(len(chunk.page_content) for chunk in chunks)}")
print(f"각 청크의 토큰 수: {list(count_tokens(chunk.page_content) for chunk in chunks)}")

# 3단계: 문서 관리
### **2 FAISS(Facebook AI Similarity Search)**
'''
- 효율적인 벡터 유사도 검색 및 클러스터링을 위한 오픈소스 벡터 저장소 
- `faiss-cpu` 패키지 설치

print('FAISS 벡터 저장소의 벡터 차원 수 (임베딩 차원 수):', len(embeddings_huggingface.embed_query("hello world")))
'''

# 벡터 저장소 생성
# FAISS 인덱스 초기화 (유클리드 거리 사용)
faiss_index = faiss.IndexFlatL2(len(embeddings_huggingface.embed_query("hello world")))
print("FAISS 인덱스 초기화 완료")

# FAISS 벡터 저장소의 벡터 차원 수 (임베딩 차원 수)
print('FAISS 벡터 저장소의 벡터 차원 수 (임베딩 차원 수):', faiss_index.d)


# FAISS 벡터 저장소 생성
faiss_db = FAISS(
    embedding_function=embeddings_huggingface,
    index=faiss_index,           # 벡터 검색을 위한 데이터 구조를 정의
    docstore=InMemoryDocstore(), # 문서 저장소 객체를 지정 - 문서의 원본 내용과 메타데이터를 보관
    index_to_docstore_id={},     # 인덱스와 문서 간의 연결을 관리 (매핑 딕셔너리)
)
# 저장된 문서의 갯수 확인
print('initial 저장된 문서의 갯수:', faiss_db.index.ntotal)

# 문서 id 생성
doc_ids = [str(uuid.uuid4()) for _ in range(len(chunks))]
print('문서 id 생성 결과:', doc_ids)
# 문서를 벡터 저장소에 저장
# 힌트: faiss_db.add_documents(chunks, ids=doc_ids) 사용
added_doc_ids = faiss_db.add_documents(chunks, ids=doc_ids)

# 벡터 저장소에 저장된 문서를 확인
print(f"{len(added_doc_ids)}개의 문서가 성공적으로 벡터 저장소에 추가되었습니다.")
print(added_doc_ids)

# mmr 검색기 생성
# 힌트: faiss_db.as_retriever(search_type='mmr', search_kwargs={'k': 3, 'fetch_k': 10, 'lambda_mult': 0.3})
# lambda_mult를 낮게 설정하여 다양성을 높임

# MMR - 다양성 고려
faiss_mmr_retriever = faiss_db.as_retriever(
    search_type='mmr',
    search_kwargs={
        'k': 3,                 # 최종적으로 반환할 문서의 수
        'fetch_k': 10,           # 유사도 기준으로 먼저 가져올 후보 문서 수 (fetch_k >= k 권장)
        'lambda_mult': 0.3,     # 유사도와 다양성의 균형 (0=최대 다양성, 1=최대 유사도, 기본값=0.5)
        # lambda_mult가 낮을수록 서로 다른 내용의 문서를, 높을수록 쿼리와 유사한 문서를 우선 선택
        },
)

template = """당신은 주어진 컨텍스트를 기반으로 정확하고 신뢰할 수 있는 답변을 제공하는 AI 어시스턴트입니다.

## 작업 지침

### 1. 컨텍스트 기반 답변 원칙
- 제공된 컨텍스트에만 기반하여 답변하세요
- 컨텍스트에 명시적으로 언급된 정보만 사용하세요
- 컨텍스트 외부의 일반 지식이나 추측을 사용하지 마세요

### 2. 외부 지식 사용 제한
- 컨텍스트에 없는 정보는 답변에 포함하지 마세요
- 일반적인 상식이나 배경 지식은 사용하지 마세요
- 오직 제공된 컨텍스트만을 근거로 답변하세요

### 3. 불확실성 처리 방법
- 컨텍스트에 정보가 불충분하거나 모호한 경우, 이를 명시하세요
- 부분적으로만 답변할 수 있는 경우, 답변 가능한 범위를 명확히 하세요
- 추측이나 가정을 피하고, 사실에 기반한 답변만 제공하세요

### 4. 답변 불가능한 경우의 처리 방법
- 컨텍스트에 질문에 대한 답변이 없는 경우, "제공된 컨텍스트에는 해당 정보가 없습니다"라고 명확히 밝히세요
- 답변을 추측하거나 만들어내지 마세요
- 답변 불가능한 이유를 간단히 설명하세요

## 컨텍스트

{context}

## 질문

{question}

## 답변 형식

다음 구조에 따라 답변을 작성하세요:

### 핵심 답변
[질문에 대한 직접적이고 명확한 답변을 한글로 작성하세요]

### 근거 제시
[답변의 근거가 되는 컨텍스트의 구체적인 부분을 인용하거나 요약하여 제시하세요]

### 추가 설명 (필요시)
[필요한 경우, 답변을 보완하거나 관련 맥락을 설명하세요]

---

**중요**: 모든 답변은 한글로 작성하고, 사실에 기반하며, 구조화된 형태로 작성되어야 합니다."""

prompt = ChatPromptTemplate.from_template(template)

# 템플릿 출력
prompt.pretty_print()

# LLM 설정
# temperature=0: 답변의 일관성을 위해 낮은 값 설정 (0~1 범위, 0에 가까울수록 일관성 높음)
llm = ChatOpenAI(
    model='gpt-4o-mini',
    temperature=0,  # 일관성 있는 답변을 위한 설정
    max_tokens=None  # 기본값 사용
)

# 문서 포맷팅 함수
# 검색된 문서들을 하나의 문자열로 결합
def format_docs(docs):
    """검색된 문서 리스트를 하나의 문자열로 포맷팅"""
    return "\n\n".join([doc.page_content for doc in docs])

# RAG 체인 구성 (LCEL 문법 사용)
# RAG 체인 생성
# 힌트: {'context': faiss_mmr_retriever | format_docs, 'question': RunnablePassthrough()} | prompt | llm | StrOutputParser()
rag_chain = {'context': faiss_mmr_retriever | format_docs, 'question': RunnablePassthrough()} | prompt | llm | StrOutputParser()    

# 체인 실행
# query = "대표적인 시퀀스 모델은 어떤 것들이 있나요?"
# output = rag_chain.invoke(query)
# print(output)

# 스트리밍 응답 생성 함수
def get_streaming_response(message: str, history) -> Iterator[str]:
    
    # RAG Chain 실행 및 스트리밍 응답 생성
    response = ""
    for chunk in rag_chain.stream(message):
        if isinstance(chunk, str):
            response += chunk
            yield response

# Gradio 인터페이스 설정
# 힌트: gr.ChatInterface(fn=get_streaming_response, title="RAG 기반 질의응답 시스템", description="...", examples=[...])
demo = gr.ChatInterface(
    fn=get_streaming_response,
    title="귀멸의칼날 정보 질의응답 시스템",
    description="RAG 기반 질의응답 시스템입니다.",
    analytics_enabled=False,  # 분석 기능 비활성화
    examples=[
        "탄지로의 호흡은?",
        "상현의 의미는?",
        "마지막 빌런은?",
    ]  # 예시 질문 (문자열 리스트만 사용)
)

# 실행
demo.launch()