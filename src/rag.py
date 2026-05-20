from langchain_community.vectorstores import FAISS
from model import get_embedding_model
from config import FAISS_DB_PATH, TOP_K_RETRIEVE, DEBUG_MODE
import os

def get_vector_db():
    """Load kho dữ liệu FAISS từ ổ đĩa"""
    try:
        if not os.path.exists(FAISS_DB_PATH):
            raise FileNotFoundError(f"FAISS DB không tìm thấy tại: {FAISS_DB_PATH}")
        
        db = FAISS.load_local(
            folder_path=FAISS_DB_PATH,
            embeddings=get_embedding_model(),
            allow_dangerous_deserialization=True
        )
        
        if DEBUG_MODE:
            print(f"✅ Đã load FAISS DB từ {FAISS_DB_PATH}")
        
        return db
    except Exception as e:
        print(f"❌ Lỗi load FAISS: {e}")
        raise

def retrieve_context(query: str) -> str:
    """Tìm kiếm tài liệu liên quan và ghép lại thành 1 đoạn"""
    try:
        db = get_vector_db()
        
        # Tìm kiếm TOP_K tài liệu gần nhất
        docs = db.similarity_search(query, k=TOP_K_RETRIEVE)
        
        if not docs:
            return "Không tìm thấy tài liệu liên quan."
        
        # Ghép các tài liệu lại
        context = "\n\n".join([doc.page_content for doc in docs])
        
        if DEBUG_MODE:
            print(f"✅ Lấy được {len(docs)} tài liệu")
        
        return context
    except Exception as e:
        print(f"❌ Lỗi retrieve context: {e}")
        return "Không thể lấy tài liệu. Vui lòng thử lại."