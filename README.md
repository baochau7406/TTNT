# 🤖 CHATBOT RAG TOEIC - PHASE 2 (Inference Pipeline)

## 📌 Mô tả
Hệ thống AI Chatbot hỗ trợ ôn thi TOEIC chạy 100% offline với:
- **RAG (Retrieval-Augmented Generation)**: Lấy tài liệu liên quan từ FAISS
- **LLM Ollama**: Sử dụng mô hình Llama 3 chạy cục bộ
- **Embeddings**: Sử dụng HuggingFace Embeddings cho tiếng Việt

---

## 🎯 Cấu trúc thư mục
```
d:/TTNT/
├── src/
│   ├── __init__.py       # Package init (trống)
│   ├── config.py         # Cấu hình hệ thống + System Prompt
│   ├── model.py          # Load LLM + Embedding Model
│   ├── rag.py            # Retrieval từ FAISS
│   └── ask.py            # Inference Pipeline + Main Loop
├── vector_db_1/          # FAISS Vector Database (từ Phase 1)
│   └── index.faiss
├── requirements.txt      # Danh sách thư viện
└── README.md            # File này
```

---

## 🚀 Hướng dẫn cài đặt & chạy

### 1️⃣ Cài đặt dependencies
```bash
pip install -r requirements.txt
```

### 2️⃣ Kiểm tra Ollama đã chạy chưa
Mở **Terminal mới** và chạy:
```bash
ollama serve
```
Đợi khi thấy `Listening on 127.0.0.1:11434` là OK.

### 3️⃣ Chạy Chatbot
```bash
cd d:\TTNT
python src/ask.py
```

Sau đó nhập câu hỏi:
```
🧑 Bạn: Thì hiện tại hoàn thành là gì?
🤖 Bot: [Trả lời từ AI]
```

Nhập `quit` để thoát.

---

## 📝 Luồng dữ liệu (Data Flow)

```
Input: Câu hỏi từ học viên
    ↓
[rag.py] retrieve_context() → Lấy 3 tài liệu gần nhất từ FAISS
    ↓
[ask.py] LangChain Chain:
    - system_prompt (Role: TOEIC Tutor)
    - context (Tài liệu từ FAISS)
    - question (Câu hỏi gốc)
    ↓
[model.py] get_llm() → Ollama Llama3 (Offline)
    ↓
Output: Câu trả lời chi tiết tiếng Việt
```

---

## 🔧 Tối ưu hóa

| Tham số | Giá trị | Ý nghĩa |
|---------|--------|---------|
| `TOP_K_RETRIEVE` | 3 | Lấy top 3 tài liệu liên quan |
| `TEMPERATURE` | 0.7 | Cân bằng giữa chính xác và sáng tạo |
| `EMBEDDING_MODEL` | `distiluse-base-multilingual-cased-v2` | Hỗ trợ tiếng Việt tốt |
| `OLLAMA_MODEL` | `llama3` | Model chạy offline |

---

## ⚠️ Troubleshooting

### ❌ Lỗi: "FAISS DB không tìm thấy"
- Kiểm tra `vector_db_1/` có tồn tại trong thư mục gốc không
- Chắc chắn đã hoàn thiện Phase 1 (tạo FAISS)

### ❌ Lỗi: "Ollama connection refused"
- Mở Terminal mới chạy `ollama serve`
- Kiểm tra firewall/antivirus có chặn port 11434 không

### ❌ Lỗi: "HuggingFace model download fail"
- Kiểm tra kết nối internet
- Model tự động download vào `~/.cache/huggingface/`

---

## 📚 Tài liệu thêm

- **LangChain Docs**: https://python.langchain.com/
- **Ollama**: https://ollama.ai/
- **FAISS**: https://github.com/facebookresearch/faiss

---

**Phase 2 hoàn thiện! Em có thể chạy thử ngay.** 🎉
