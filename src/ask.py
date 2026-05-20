from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from model import get_llm
from rag import retrieve_context
from config import SYSTEM_PROMPT_TOEIC, PROMPT_TEMPLATE, DEBUG_MODE

def get_bot_response(user_query: str) -> str:
    """
    Hàm chính: Nhận câu hỏi từ học viên → Lấy context từ FAISS 
    → Gửi vào LLM → Trả lời
    """
    try:
        if DEBUG_MODE:
            print(f"\n🧑 Câu hỏi: {user_query}")
        
        # 1. Khởi tạo LLM và Template
        llm = get_llm()
        prompt = PromptTemplate(
            input_variables=["system_prompt", "context", "question"],
            template=PROMPT_TEMPLATE,
        )
        
        # 2. Định nghĩa luồng LCEL (Retriever -> Prompt -> LLM -> Output Parser)
        chain = (
            {
                "system_prompt": lambda x: SYSTEM_PROMPT_TOEIC,
                "context": lambda x: retrieve_context(x),  # Tự động đi tìm tài liệu
                "question": RunnablePassthrough(),         # Nhận câu hỏi gốc
            }
            | prompt
            | llm
            | StrOutputParser() # Tự động bóc tách text từ AI
        )
        
        # 3. Kích hoạt toàn bộ chuỗi
        response = chain.invoke(user_query)
        
        if DEBUG_MODE:
            print(f"✅ Lấy response từ Ollama")
        
        return response
    
    except Exception as e:
        error_msg = f"Lỗi xử lý: {e}"
        print(f"❌ {error_msg}")
        return f"Xin lỗi, hệ thống gặp lỗi. Chi tiết: {str(e)[:100]}"

# Test chạy thử luôn trên Terminal
if __name__ == "__main__":
    print("\n" + "="*50)
    print("🤖 CHATBOT RAG TOEIC - PHASE 2")
    print("="*50)
    print("Nhập 'quit' để thoát\n")
    
    while True:
        try:
            cau_hoi = input("\n🧑 Bạn: ").strip()
            if cau_hoi.lower() == 'quit':
                print("\n👋 Cảm ơn đã sử dụng! Tạm biệt.")
                break
            
            if not cau_hoi:
                print("⚠️ Vui lòng nhập câu hỏi.")
                continue
            
            tra_loi = get_bot_response(cau_hoi)
            print(f"\n🤖 Bot: {tra_loi}")
        
        except KeyboardInterrupt:
            print("\n👋 Thoát chương trình.")
            break
        except Exception as e:
            print(f"❌ Lỗi: {e}")