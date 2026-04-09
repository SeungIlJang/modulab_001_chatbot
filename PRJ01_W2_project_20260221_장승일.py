import os
import warnings
import os
from glob import glob
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.utils.math import cosine_similarity
from langchain_core.documents import Document
import uuid
import faiss 
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS

load_dotenv()

# Tokenizers 병렬 처리 경고 억제
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 경고 억제 (선택사항)
warnings.filterwarnings('ignore', category=UserWarning)


# PDF 로더 초기화
# pdf_loader = PyPDFLoader('./data/transformer_s.pdf')
pdf_loader = PyPDFLoader('./data/kimetsu_rag_demon_slayer_extended.pdf')
# 동기 로딩
pdf_docs = pdf_loader.load()
print(f'PDF 문서 개수: {len(pdf_docs)}')

# Hugging Face의 임베딩 모델 생성
embeddings_huggingface = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")


# 토크나이저 직접 접근
tokenizer = embeddings_huggingface._client.tokenizer



'''
# 토크나이저를 사용한 예시
text = "테스트 텍스트입니다."
tokens = tokenizer(text)
print('토크나이저 결과:', tokens)

# 토크나이저 설정 확인
print('최대 토큰 길이:', tokenizer.model_max_length)  # 최대 토큰 길이
print('어휘 크기:', tokenizer.vocab_size)        # 어휘 크기
'''


# 토큰 수를 계산하는 함수
def count_tokens(text):
    return len(tokenizer(text)['input_ids'])



'''
# 토큰 수 계산
text = "테스트 텍스트입니다."
print('토큰 수:', count_tokens(text))
'''


# 텍스트 분할기 생성
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,                      
    chunk_overlap=100,           
    length_function=count_tokens,         # 토큰 수를 기준으로 분할 (len, count_tokens 중에서 선택)
    separators=["\n\n", "\n",],   # 구분자 - 재귀적으로 순차적으로 적용 
)

# 텍스트 분할
chunks = text_splitter.split_documents(pdf_docs)
print(f"생성된 텍스트 청크 수: {len(chunks)}")
print(f"각 청크의 길이: {list(len(chunk.page_content) for chunk in chunks)}")
print(f"각 청크의 토큰 수: {list(count_tokens(chunk.page_content) for chunk in chunks)}")

# 청크의 텍스트 확인
# print(chunks[2].page_content)




'''

# Chroma 벡터 저장소 생성하기
chroma_db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings_huggingface,    # huggingface 임베딩 사용
    collection_name="db_transformer_cosine",    # 컬렉션 이름
    persist_directory="./chroma_db",
    collection_metadata = {'hnsw:space': 'cosine'}, # l2, ip, cosine 중에서 선택 
)
'''

'''
# 현재 저장된 컬렉션 데이터 확인
# chroma_db.get()

print('컬렉션 데이터 수:', chroma_db._collection.count())

chroma_k_retriever = chroma_db.as_retriever(
    search_kwargs={"k": 2},
)

query = "대표적인 시퀀스 모델은 어떤 것들이 있나요?"
retrieved_docs = chroma_k_retriever.invoke(query)

print(f"쿼리: {query}")
print("검색 결과:")
for i, doc in enumerate(retrieved_docs, 1):
    print(f"-{i}-\n{doc.page_content[:100]}...{doc.page_content[-100:]} [출처: {doc.metadata['source']}]")
    print("-" * 100)

# Chroma 벡터DB에서 cosine 유사도를 기준으로 특정 임계값 이상의 문서만 추출하는 검색기(retriever) 생성
chroma_threshold_retriever = chroma_db.as_retriever(
    search_type='similarity_score_threshold',   # 검색 방식: 지정한 유사도 점수 임계값을 넘는 문서들만 반환 (cosine 유사도 기반)
    search_kwargs={
        'score_threshold': 0.5,   # 임계값: cosine 유사도 0.5(이상)인 문서들 중에서만 검색
        'k': 5                    # 최대 반환 문서 수: 5개
    }
)

query = "대표적인 시퀀스 모델은 어떤 것들이 있나요?"
retrieved_docs = chroma_threshold_retriever.invoke(query)

print(f"쿼리: {query}")
print("검색 결과:")
for i, doc in enumerate(retrieved_docs, 1):
    # 내가 찾고 싶은 질문(query)과 문서의 내용을 각각 숫자로 바꿔줘요 (이걸 임베딩이라고 해요)
    # 두 숫자 묶음(벡터)이 얼마나 비슷한지 점수를 계산해요 (코사인 유사도라고 불러요)
    score = cosine_similarity(
        [embeddings_huggingface.embed_query(query)],              # 질문을 숫자로 바꿔줘요
        [embeddings_huggingface.embed_query(doc.page_content)]    # 문서 내용을 숫자로 바꿔줘요
    )[0][0]  # 점수만 꺼내와요

    # 문서 앞뒤 100글자와 점수를 보여줘요
    print(f"-{i}-\n{doc.page_content[:100]}...{doc.page_content[-100:]} [유사도: {score}]")
    print("-" * 100)    

    # MMR - 다양성 고려
chroma_mmr = chroma_db.as_retriever(
    search_type='mmr',
    search_kwargs={
        'k': 3,                 # 최종적으로 반환할 문서의 수
        'fetch_k': 8,           # 유사도 기준으로 먼저 가져올 후보 문서 수 (fetch_k >= k 권장)
        'lambda_mult': 0.5,     # 유사도와 다양성의 균형 (0=최대 다양성, 1=최대 유사도, 기본값=0.5)
        # lambda_mult가 낮을수록 서로 다른 내용의 문서를, 높을수록 쿼리와 유사한 문서를 우선 선택
        },
)


query = "대표적인 시퀀스 모델은 어떤 것들이 있나요?"
retrieved_docs = chroma_mmr.invoke(query)

print(f"쿼리: {query}")
print("검색 결과:")
for i, doc in enumerate(retrieved_docs, 1):
    score = cosine_similarity(
        [embeddings_huggingface.embed_query(query)], 
        [embeddings_huggingface.embed_query(doc.page_content)]
        )[0][0]
    print(f"-{i}-\n{doc.page_content[:100]}...{doc.page_content[-100:]} [유사도: {score}]")
    print("-" * 100)

    # 메타데이터 확인
print(chunks[0].metadata)
'''

'''
# 문서 객체의 metadata를 이용한 필터링
chrom_metadata = chroma_db.as_retriever(
    search_kwargs={
        'filter': {'source': './data/transformer_s.pdf'},
        'k': 5, 
        }
)

query = "대표적인 시퀀스 모델은 어떤 것들이 있나요?"
retrieved_docs = chrom_metadata.invoke(query)

print(f"쿼리: {query}")
print("검색 결과:")
for i, doc in enumerate(retrieved_docs, 1):
    print(f"-{i}-\n{doc.page_content} [출처: {doc.metadata['source']}]")
    print("-" * 100)

# page_content를 이용한 필터링
# 아래 코드는 문서 중에서 'recurrent'라는 단어가 들어있는 것만 2개 골라주는 코드예요.
chroma_content = chroma_db.as_retriever(
    search_kwargs={
        'k': 2,  # 찾는 문서 수를 2개로 해요.
        'where_document': {'$contains': 'recurrent'},  # 'recurrent'라는 단어가 들어있는 문서만 찾아요.
        }
)

query = "대표적인 시퀀스 모델은 어떤 것들이 있나요?"  # 우리가 궁금한 질문이에요.
retrieved_docs = chroma_content.invoke(query)  # 위에서 설정한 조건에 맞는 문서를 찾아서 가져와요.

print(f"쿼리: {query}")  # 우리가 무슨 질문 했는지 보여줘요.
print("검색 결과:")      # 찾아낸 결과들을 보여줘요.
for i, doc in enumerate(retrieved_docs, 1):  # 찾아온 문서들을 하나씩 보여줄 거예요.
    print(f"-{i}-\n{doc.page_content} [출처: {doc.metadata['source']}]")  # 문서 내용과 어디서 찾았는지 알려줘요.
    print("-" * 100) 
'''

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

'''
query = "대표적인 시퀀스 모델은 어떤 것들이 있나요?"
retrieved_docs = faiss_mmr_retriever.invoke(query)

print(f"쿼리: {query}")
print("검색 결과:")
for i, doc in enumerate(retrieved_docs, 1):
    score = cosine_similarity(
        [embeddings_huggingface.embed_query(query)], 
        [embeddings_huggingface.embed_query(doc.page_content)]
        )[0][0]
    print(f"-{i}-\n{doc.page_content[:100]}...{doc.page_content[-100:]} [유사도: {score}]")
    print("-" * 100)

'''
'''
# 새로운 문서 추가
new_doc = Document(
    page_content="쿠버네티스 클러스터 운영 가이드",
    metadata={"type": "tutorial", "author": "김미영"}
)
new_id = str(uuid.uuid4())
added_doc_ids = faiss_db.add_documents(documents=[new_doc], ids=[new_id])
print(f"새 문서 추가 완료: {new_id}")

# 벡터 저장소에 저장된 문서를 확인
print(f"{len(added_doc_ids)}개의 문서가 성공적으로 벡터 저장소에 추가되었습니다.")
print(added_doc_ids)
# 추가 후 저장된 문서의 갯수 확인
print('추가 후 저장된 문서의 갯수:', faiss_db.index.ntotal)
# 저장된 인덱스 확인
print('저장된 인덱스:', faiss_db.index_to_docstore_id)
# 저장된 문서 객체를 확인
print('저장된 문서 객체:', faiss_db.docstore._dict)
# 저장된 문서 검색
print('저장된 문서 검색:', faiss_db.docstore.search(new_id))


# 특정 문서 삭제 (첫 번째 문서 삭제)
delete_id = added_doc_ids[0]
faiss_db.delete(ids=[delete_id])
print(f"문서 삭제 완료: {delete_id}")

# 삭제 후 저장된 문서의 갯수 확인
print('삭제 후 저장된 문서의 갯수:', faiss_db.index.ntotal)
'''

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
import gradio as gr
from typing import Iterator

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
    max_tokens=None,  # 기본값 사용
    timeout=None  # 기본값 사용
)

# 문서 포맷팅 함수
# 검색된 문서들을 하나의 문자열로 결합
def format_docs(docs):
    """검색된 문서 리스트를 하나의 문자열로 포맷팅"""
    return "\n\n".join([doc.page_content for doc in docs])

# RAG 체인 구성 (LCEL 문법 사용)
# 1. RunnableParallel: context와 question을 병렬로 처리
#    - context: retriever로 검색 → format_docs로 포맷팅
#    - question: 사용자 입력을 그대로 전달
# 2. prompt: ChatPromptTemplate으로 프롬프트 포맷팅
# 3. llm: ChatOpenAI로 답변 생성
# 4. StrOutputParser: 문자열만 추출
# rag_chain = (
#     RunnableParallel({
#         "context": faiss_mmr_retriever | RunnableLambda(format_docs),  # 검색 결과를 context로 전달
#         "question": RunnablePassthrough()  # 사용자 질문을 그대로 question으로 전달
#     })
#     | prompt  # 프롬프트에 context와 question 전달
#     | llm  # LLM으로 답변 생성
#     | StrOutputParser()  # 문자열 부분만 출력
# )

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
    title="RAG 기반 질의응답 시스템",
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