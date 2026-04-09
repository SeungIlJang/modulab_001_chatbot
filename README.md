# modulab_001_chatbot

LangChain·LangGraph·Gradio 기반 챗봇·RAG 실습 및 프로젝트 모음입니다.

## 요구 사항

- **Python**: `3.12` (`pyproject.toml` 기준)
- **API 키**: OpenAI 등 사용하는 노트북·스크립트에 맞게 `.env`에 설정

## 설치

이 저장소를 클론한 뒤 프로젝트 루트에서 의존성을 설치합니다.

```bash
git clone https://github.com/SeungIlJang/modulab_001_chatbot.git
cd modulab_001_chatbot
```

**uv 사용 예시**

```bash
uv sync
```

**pip 사용 예시**

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

## 환경 변수

프로젝트 루트에 `.env` 파일을 두고, 사용하는 서비스에 맞게 키를 넣습니다.

```env
OPENAI_API_KEY=your_key_here
# 필요 시: LANGCHAIN_API_KEY, GOOGLE_API_KEY 등
```

## 프로젝트 구성 (요약)

| 구분 | 내용 |
|------|------|
| **노트북 (W1)** | LangChain 기초, Gradio 챗봇, LangSmith·LCEL 등 |
| **노트북 (W2)** | 토큰·임베딩, 문서 로더, 스플리터, 벡터스토어, RAG 파이프라인, 리트리버 |
| **노트북 (W3)** | 프롬프트 엔지니어링, Langfuse, 채팅 히스토리, Housing FAQ 챗봇 등 |
| **스크립트** | Gradio·RAG·LangGraph 에이전트 연동 예제 (`PRJ01_*_장승일.py` 등) |
| **data/** | FAQ·도메인 텍스트 샘플 (예: 귀멸의 칼날 Q50, 주택 FAQ 등) |

주요 실행 예시는 각 파일 상단 주석·노트북 설명을 따르면 됩니다.

## GitHub에 올리기 (참고)

처음 연결할 때:

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/SeungIlJang/modulab_001_chatbot.git
git push -u origin main
```

이미 `origin`이 있으면 URL만 바꿀 때:

```bash
git remote set-url origin https://github.com/SeungIlJang/modulab_001_chatbot.git
```

## 라이선스

저장소 소유자 정책에 따릅니다. (미지정 시 필요에 따라 `LICENSE`를 추가하세요.)
