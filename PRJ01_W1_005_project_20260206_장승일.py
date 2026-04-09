# 필수 라이브러리 임포트
from dotenv import load_dotenv

# .env 파일에서 환경 변수 로드
load_dotenv()
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
import gradio as gr
import base64
import traceback

def convert_to_url(image_path):
    """이미지를 URL 형식으로 변환"""
    with open(image_path, "rb") as image_file:
        # 이미지를 base64로 인코딩
        encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
        return f"data:image/jpeg;base64,{encoded_string}"
        

# 메시지 플레이스홀더가 있는 프롬프트 템플릿 정의
prompt = ChatPromptTemplate.from_messages([
    ("system", "여행 일정을 계획해주는 AI 어시스턴트. "
                "이미지 분석 전문 여행지 추천 어시스턴트. "
                "사용자의 선호도에 맞는 여행 일정을 생성. "
                "구체적인 정보 (날짜,장소,예산등)를 포함. "
                "여행일정을 물어보면 꼭 대답해야해. "
                "모든 대답은 한국어 필수"
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{user_input}")
])

# LLM 모델 정의
model = ChatOpenAI(
    model="gpt-4.1-nano", 
    temperature=0.7, 
    top_p=0.9,
    presence_penalty=0.3,
    frequency_penalty=0.3,
    )

# model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
# chain =  model | StrOutputParser()
# 프롬프트 템플릿 + LLM 모델 + 출력파서를 연결하여 체인 생성
chain = prompt | model | StrOutputParser()

# 사용자 메시지를 처리하고 AI 응답을 생성하는 함수 (chat_history 사용)
def answer_invoke(message, history):
    
    if isinstance(message, dict):
        # 텍스트와 파일 추출
        text = message.get("text", "")
        
        # 히스토리와 현재 메시지에서 모든 파일 경로 추출
        filepath_list = []
        
        # 히스토리에서 이미지 파일 추출
        print("History:", history,"\n")  # 디버깅용
        for exchange in history:
            try:
                # Gradio history 형식: List[Tuple[user_message, assistant_message]] 또는 List[Dict]
                if isinstance(exchange, (list, tuple)) and len(exchange) > 0:
                    user_message = exchange[0]
                    if isinstance(user_message, tuple):  # 이미지 메시지 확인
                        filepath_list.append(user_message[0])
                elif isinstance(exchange, dict):
                    # 딕셔너리 형식인 경우 (멀티모달에서 사용될 수 있음)
                    user_message = exchange.get("user") or exchange.get(0)
                    if isinstance(user_message, tuple):
                        filepath_list.append(user_message[0])
                elif hasattr(exchange, '__getitem__'):
                    # 인덱싱을 지원하는 다른 형식
                    try:
                        user_message = exchange[0]
                        if isinstance(user_message, tuple):
                            filepath_list.append(user_message[0])
                    except (KeyError, IndexError, TypeError):
                        pass  # 예상치 못한 형식이면 건너뛰기
            except (KeyError, IndexError, TypeError, AttributeError) as e:
                print(f"히스토리 항목 처리 중 오류 (건너뜀): {e}, exchange 타입: {type(exchange)}")
                continue  # 에러가 발생하면 해당 항목만 건너뛰고 계속 진행
        
        # 현재 메시지의 파일들도 추가
        files = message.get("files", [])
        filepath_list.extend(files)
        
        print("Filepath list:", filepath_list,"\n")  # 디버깅용
        
        if filepath_list:
            # 모든 이미지 처리
            image_urls = []
            for file_path in filepath_list:
                try:
                    image_url = convert_to_url(file_path)
                    # ChatGoogleGenerativeAI https://ai.google.dev/gemini-api/docs/openai
                    # image_urls.append({"type": "image_url", "image_url": image_url})
                    # ChatOpenAI https://platform.openai.com/docs/guides/images-vision
                    # image_urls.append({"type": "image_url", "image_url": {"url": image_url}})
                    image_urls.append({"type": "input_image", "image_url": image_url})
                except Exception as e:
                    print(f"이미지 처리 중 오류 발생: {e}")
                    continue
            
            if not image_urls:
                return "이미지 처리 중 오류가 발생했습니다."
            
            # 메시지 구성
            # content = [
            #     {"type": "text", "text": text if text else "이 이미지들에 대해 설명해주세요."},
            #     *image_urls
            # ]

            # ChatOpenAI
            content = [
                {"type": "text", "text": text if text else "이 이미지들에 대해 설명해주세요."},
                *image_urls  # 리스트를 펼쳐서 추가
            ]
            print("content:",content,"\n")
            
            ''' alt_text 어디서 생기는지 알수가 없다. 일잔 OPEN_AI에는 알수없는 파라미터라고 에러를 발행해서 일단 지운다.
             Error code: 400 - {'error': {'message': "Unknown parameter: 'messages[3].content[0].alt_text'.", 'type': 'invalid_request_error', 'param': 'messages[3].content[0].alt_text', 'code': 'unknown_parameter'}}
            '''
            
            # alt_text 제거 함수
            def clean_content(content):
                """content에서 alt_text를 제거하고 OpenAI 형식으로 변환"""
                if isinstance(content, list):
                    cleaned = []
                    for item in content:
                        if isinstance(item, dict):
                            # alt_text 제거
                            item_copy = {k: v for k, v in item.items() if k != 'alt_text'}
                            # 'type': 'file'을 'type': 'image_url'로 변환하고 형식 맞추기
                            if item_copy.get('type') == 'file' and 'file' in item_copy:
                                file_info = item_copy['file']
                                file_path = file_info.get('path', '')
                                if file_path:
                                    try:
                                        image_url = convert_to_url(file_path)
                                        cleaned.append({"type": "image_url", "image_url": {"url": image_url}})
                                    except:
                                        pass  # 파일을 읽을 수 없으면 건너뛰기
                            else:
                                cleaned.append(item_copy)
                        else:
                            cleaned.append(item)
                    return cleaned
                elif isinstance(content, dict):
                    return {k: v for k, v in content.items() if k != 'alt_text'}
                return content
            
            history_messages = []
            for msg in history:
                if msg['role'] == "user":
                    c = msg['content']
                    if isinstance(c, dict):
                        c = c.get("text", "") or ""
                    elif isinstance(c, list):
                        c = clean_content(c)  # alt_text 제거 및 형식 변환
                    history_messages.append(HumanMessage(content=c))
                elif msg['role'] == "assistant":
                    ac = msg['content']
                    if isinstance(ac, dict):
                        ac = ac.get("text", "") or ""
                    elif isinstance(ac, list):
                        ac = clean_content(ac)  # alt_text 제거
                    history_messages.append(AIMessage(content=ac))
            print('image->history_messages',history_messages)          
            print('content->user_input',content) 
            try:
                response = chain.invoke({
                    "chat_history": history_messages,
                    "user_input": content  
                })
                return response  
            except Exception as e:
                error_detail = f""" image:
                                에러 타입: {type(e).__name__}
                                에러 메시지: {str(e)}
                                상세 정보: {repr(e)}
                                Traceback:
                                {traceback.format_exc()}
                                """
                print(error_detail)  # 콘솔출력
                return f"모델 응답 생성 중 오류가 발생했습니다:\n에러 타입: {type(e).__name__}\n에러 메시지: {str(e)}"
        
        # 텍스트만 입력된 경우
        if text:
            history_messages = []
            for msg in history:
                if msg['role'] == "user":
                    c = msg['content']
                    if isinstance(c, dict):
                        c = c.get("text", "") or ""
                    history_messages.append(HumanMessage(content=c))
                elif msg['role'] == "assistant":
                    ac = msg['content']
                    if isinstance(ac, dict):
                        ac = ac.get("text", "") or ""
                    history_messages.append(AIMessage(content=ac))
                    
            content = [
                {"type": "input_text", "text": text},
                # [{'type': 'input_image', 'image_url': ''}]
                
            ]        
            print('text->history_messages',history_messages)        
            print('text->user_input',content)   
            
            # alt_text 제거 함수
            def clean_content(content):
                """content에서 alt_text를 제거하고 OpenAI 형식으로 변환"""
                if isinstance(content, list):
                    cleaned = []
                    for item in content:
                        if isinstance(item, dict):
                            # alt_text 제거
                            item_copy = {k: v for k, v in item.items() if k != 'alt_text'}
                            # 'type': 'file'을 'type': 'image_url'로 변환하고 형식 맞추기
                            if item_copy.get('type') == 'file' and 'file' in item_copy:
                                file_info = item_copy['file']
                                file_path = file_info.get('path', '')
                                if file_path:
                                    try:
                                        image_url = convert_to_url(file_path)
                                        cleaned.append({"type": "image_url", "image_url": {"url": image_url}})
                                    except:
                                        pass  # 파일을 읽을 수 없으면 건너뛰기
                            else:
                                cleaned.append(item_copy)
                        else:
                            cleaned.append(item)
                    return cleaned
                elif isinstance(content, dict):
                    return {k: v for k, v in content.items() if k != 'alt_text'}
                return content
            
            # history_messages에서 alt_text 제거
            cleaned_history_messages = []
            for msg in history_messages:
                if hasattr(msg, 'content'):
                    cleaned_content = clean_content(msg.content)
                    # 새로운 메시지 객체 생성 (타입에 맞게)
                    if isinstance(msg, HumanMessage):
                        cleaned_history_messages.append(HumanMessage(content=cleaned_content))
                    elif isinstance(msg, AIMessage):
                        cleaned_history_messages.append(AIMessage(content=cleaned_content))
                    else:
                        cleaned_history_messages.append(msg)
                else:
                    cleaned_history_messages.append(msg)
            
            # content에서도 alt_text 제거
            cleaned_content = clean_content(content)
            
            try:
                response = chain.invoke({
                    "chat_history": cleaned_history_messages,
                    "user_input": cleaned_content
                })
                return response  # StrOutputParser()로 인해 이미 문자열
            except Exception as e:
                error_detail = f""" text:
                에러 타입: {type(e).__name__}
                에러 메시지: {str(e)}
                상세 정보: {repr(e)}
                Traceback:
                {traceback.format_exc()}
                """
                print(error_detail)  # 콘솔출력
                return f"모델 응답 생성 중 오류가 발생했습니다:\n에러 타입: {type(e).__name__}\n에러 메시지: {str(e)}"

        return "텍스트나 이미지를 입력해주세요."
    return "텍스트나 이미지를 입력해주세요."


    

# Gradio ChatInterface 객체 생성
demo = gr.ChatInterface(
    fn=answer_invoke,         # 메시지 처리 함수
    title="이미지 분석 여행지 추천 어시스턴트", # 채팅 인터페이스의 제목
    description="이미지 분석 여행지 추천 어시스턴트입니다.",
    analytics_enabled=False,
    multimodal=True,
    textbox=gr.MultimodalTextbox(placeholder="텍스트를 입력하거나 이미지를 업로드해주세요.", file_count="multiple", file_types=["image"]),
    )

# Gradio 인터페이스 실행
demo.launch()





