from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from config import EMBEDDING_MODEL_NAME, OLLAMA_MODEL_NAME, TEMPERATURE, DEBUG_MODE

def get_embedding_model():
    """
    Khởi tạo model nhúng (Embedding) cho tiếng Việt.
    Vector được chuẩn hóa để tính Cosine Distance.
    """
    try:
        model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            encode_kwargs={"normalize_embeddings": True} 
        )
        
        if DEBUG_MODE:
            print(f"✅ Đã load Embedding model: {EMBEDDING_MODEL_NAME}")
        
        return model
    except Exception as e:
        print(f"❌ Lỗi load Embedding model: {e}")
        raise

def get_llm():
    """
    Khởi tạo LLM (Large Language Model) từ Ollama.
    Mô hình chạy 100% offline trên máy cá nhân.
    """
    try:
        llm = Ollama(
            model=OLLAMA_MODEL_NAME,
            temperature=TEMPERATURE
        )
        
        if DEBUG_MODE:
            print(f"✅ Đã kết nối Ollama - Model: {OLLAMA_MODEL_NAME}")
        
        return llm
    except Exception as e:
        print(f"❌ Lỗi kết nối Ollama: {e}")
        print("⚠️ Hãy kiểm tra Ollama đã chạy chưa: ollama serve")
        raise