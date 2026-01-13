"""
Configuration file for Gemini RAG Chatbox
Thay đổi settings tại đây thay vì sửa code chính
"""

# =============================================================================
# GEMINI MODEL CONFIGURATION
# =============================================================================

# Model hiện tại đang sử dụng
# Dùng Gemini 2.5 Flash - model mới nhất, nhanh và mạnh
GEMINI_MODEL = 'models/gemini-2.5-flash'

# Các model có sẵn (uncomment để chuyển đổi):
# 
# GEMINI_MODEL = 'models/gemini-2.5-flash'        # ⭐⭐⭐ MỚI NHẤT - Khuyên dùng
# - Model: Gemini 2.5 Flash (Stable)
# - Context: Lên đến 1 triệu tokens
# - Đặc điểm: Nhanh, mạnh, hỗ trợ multimodal
# - Phù hợp: Tất cả các use case
#
# GEMINI_MODEL = 'models/gemini-2.5-pro'          # 🧠🧠🧠 THÔNG MINH NHẤT
# - Model: Gemini 2.5 Pro (Stable - June 2025)
# - Đặc điểm: Thông minh nhất, phân tích sâu
# - Phù hợp: Câu hỏi phức tạp, phân tích chuyên sâu
#
# GEMINI_MODEL = 'models/gemini-2.0-flash'        # ⚡⚡ Rất nhanh
# - Model: Gemini 2.0 Flash
# - Đặc điểm: Nhanh, versatile, multimodal
# - Phù hợp: Scaling across diverse tasks
#
# GEMINI_MODEL = 'models/gemini-2.0-flash-lite'   # 💨 Siêu nhẹ
# - Model: Gemini 2.0 Flash-Lite (Stable)
# - Đặc điểm: Rất nhẹ, rất nhanh, quota cao
# - Phù hợp: Chatbot đơn giản, response nhanh
#
# GEMINI_MODEL = 'models/gemini-2.0-flash-exp'    # 🧪 Experimental
# - Model: Gemini 2.0 Flash Experimental
# - Đặc điểm: Tính năng mới nhất
# - Cảnh báo: Có thể hết quota nhanh

# =============================================================================
# RAG CONFIGURATION
# =============================================================================

# Số lượng documents tương tự được truy xuất cho mỗi query
RAG_TOP_K = 3

# Embedding model (Sentence Transformers)
EMBEDDING_MODEL = 'all-MiniLM-L6-v2'

# =============================================================================
# FLASK CONFIGURATION
# =============================================================================

# Flask server port
FLASK_PORT = 5000

# Debug mode
FLASK_DEBUG = True

# =============================================================================
# PROMPTS
# =============================================================================

# System prompt khi có context từ documents
RAG_PROMPT_TEMPLATE = """Dựa trên thông tin sau đây:

{context}

Hãy trả lời câu hỏi: {question}

Nếu thông tin không đủ để trả lời, hãy nói rõ điều đó."""

# System prompt khi không có context
NO_CONTEXT_PROMPT = "{question}"