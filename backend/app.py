from flask import Flask, request, jsonify
from flask_cors import CORS
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
from dotenv import load_dotenv
from config import (
    GEMINI_MODEL, 
    RAG_TOP_K, 
    EMBEDDING_MODEL,
    FLASK_PORT,
    FLASK_DEBUG,
    RAG_PROMPT_TEMPLATE,
    NO_CONTEXT_PROMPT
)
import PyPDF2
from docx import Document
from io import BytesIO
import base64

# Thêm OCR support
try:
    from pdf2image import convert_from_bytes
    import pytesseract
    OCR_AVAILABLE = True
    print("✓ OCR support available (pytesseract + pdf2image)")
except ImportError:
    OCR_AVAILABLE = False
    print("⚠ OCR not available. Install: pip install pytesseract pdf2image Pillow")
    print("  For Windows: Also download Tesseract from https://github.com/UB-Mannheim/tesseract/wiki")

load_dotenv()

app = Flask(__name__)
CORS(app)

# Tăng giới hạn request size (100MB)
# RAG = AI ưu tiên và dựa vào tài liệu bạn upload để trả lời, nhưng nó vẫn dùng khả năng ngôn ngữ của model để diễn đạt, chứ không copy y nguyên.
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024

# Lấy API key từ environment
GOOGLE_API_KEY = os.getenv('GOOGLE_AI_API_KEY')

if not GOOGLE_API_KEY:
    print("=" * 50)
    print("⚠️ CẢNH BÁO: Không tìm thấy GOOGLE_AI_API_KEY")
    print("=" * 50)
    print("Hãy làm theo các bước sau:")
    print("1. Tạo file .env trong thư mục backend")
    print("2. Thêm dòng: GOOGLE_AI_API_KEY=your_api_key_here")
    print("3. Lấy API key tại: https://aistudio.google.com/app/apikey")
    print("=" * 50)
    raise ValueError("GOOGLE_AI_API_KEY not found in environment variables")

# Cấu hình Google AI
client = genai.Client(api_key=GOOGLE_API_KEY)

# Khởi tạo embedding model từ config
embedding_model = SentenceTransformer(EMBEDDING_MODEL)

# Lưu trữ documents và vector store
documents = []  # Lưu toàn bộ nội dung file
document_metadata = []  # Lưu thông tin về nguồn gốc file
chunks = []  # Lưu chunks để search
chunk_to_doc_map = []  # Map từ chunk index về document index
embeddings = None
index = None

def extract_text_from_pdf_ocr(file_content):
    """Trích xuất text từ PDF bằng OCR (cho file scan)"""
    if not OCR_AVAILABLE:
        return None
    
    try:
        print("Attempting OCR extraction...")
        # Convert PDF to images
        images = convert_from_bytes(file_content, dpi=300)
        
        text = ""
        for i, image in enumerate(images):
            print(f"OCR processing page {i + 1}/{len(images)}...")
            page_text = pytesseract.image_to_string(image, lang='vie+eng')
            text += page_text + "\n"
            print(f"Page {i + 1}: extracted {len(page_text)} chars via OCR")
        
        result = text.strip()
        print(f"Total OCR text extracted: {len(result)} characters")
        return result if result else None
    except Exception as e:
        print(f"Error in OCR extraction: {e}")
        import traceback
        traceback.print_exc()
        return None

def extract_text_from_pdf(file_content):
    """Trích xuất text từ PDF (thử normal extraction trước, sau đó OCR)"""
    try:
        pdf_file = BytesIO(file_content)
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        text = ""
        
        print(f"PDF has {len(pdf_reader.pages)} pages")
        
        for page_num, page in enumerate(pdf_reader.pages):
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
            print(f"Page {page_num + 1}: extracted {len(page_text) if page_text else 0} chars")
        
        result = text.strip()
        
        # Nếu không extract được text (file scan), thử OCR
        if not result or len(result) < 50:
            print("⚠ Low or no text extracted. This might be a scanned PDF.")
            if OCR_AVAILABLE:
                print("🔄 Trying OCR extraction...")
                ocr_result = extract_text_from_pdf_ocr(file_content)
                if ocr_result:
                    return ocr_result
            else:
                print("❌ OCR not available. Cannot extract text from scanned PDF.")
                print("   Install with: pip install pytesseract pdf2image Pillow")
                return None
        
        print(f"Total PDF text extracted: {len(result)} characters")
        return result if result else None
    except Exception as e:
        print(f"Error extracting PDF: {e}")
        import traceback
        traceback.print_exc()
        return None

def extract_text_from_docx(file_content):
    """Trích xuất text từ DOCX"""
    try:
        docx_file = BytesIO(file_content)
        doc = Document(docx_file)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        result = text.strip()
        print(f"DOCX text extracted: {len(result)} characters")
        return result
    except Exception as e:
        print(f"Error extracting DOCX: {e}")
        import traceback
        traceback.print_exc()
        return None

def extract_text_from_txt(file_content):
    """Trích xuất text từ TXT"""
    try:
        text = file_content.decode('utf-8').strip()
        print(f"TXT text extracted: {len(text)} characters")
        return text
    except Exception as e:
        try:
            text = file_content.decode('latin-1').strip()
            print(f"TXT text extracted (latin-1): {len(text)} characters")
            return text
        except:
            print(f"Error extracting TXT: {e}")
            return None

def process_file(file_data, filename):
    """Xử lý file và trích xuất text"""
    try:
        print(f"Processing file: {filename}")
        print(f"File data type: {type(file_data)}")
        
        # Decode base64 nếu cần
        if isinstance(file_data, str):
            # Kiểm tra xem có phải base64 data URL không
            if file_data.startswith('data:'):
                # Format: data:application/pdf;base64,JVBERi0xLj...
                if ';base64,' in file_data:
                    file_data = file_data.split(';base64,')[1]
                    print(f"Extracted base64 data from data URL")
            
            # Decode base64
            try:
                file_data = base64.b64decode(file_data)
                print(f"Decoded base64 to {len(file_data)} bytes ({len(file_data)/1024:.2f} KB)")
            except Exception as decode_error:
                print(f"Base64 decode error: {decode_error}")
                return None
        
        file_extension = filename.lower().split('.')[-1]
        print(f"File extension: {file_extension}")
        
        text = None
        if file_extension == 'pdf':
            text = extract_text_from_pdf(file_data)
        elif file_extension in ['docx', 'doc']:
            text = extract_text_from_docx(file_data)
        elif file_extension == 'txt':
            text = extract_text_from_txt(file_data)
        else:
            print(f"Unsupported file type: {file_extension}")
            return None
        
        if text:
            print(f"✓ Successfully extracted {len(text)} characters from {filename}")
        else:
            print(f"✗ No text extracted from {filename}")
            
        return text
        
    except Exception as e:
        print(f"Error in process_file: {e}")
        import traceback
        traceback.print_exc()
        return None

def create_chunks(text, chunk_size=1000, overlap=200):
    """Chia text thành chunks với overlap"""
    if not text:
        return []
    
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end]
        
        if chunk.strip():  # Chỉ thêm chunk không rỗng
            chunks.append(chunk)
        
        start = end - overlap
        if end >= text_len:
            break
    
    return chunks

def create_vector_store(all_chunks):
    """Tạo FAISS vector store từ chunks"""
    global embeddings, index
    
    if not all_chunks:
        return
    
    try:
        print(f"Creating embeddings for {len(all_chunks)} chunks...")
        # Tạo embeddings theo batch để tránh memory issues
        batch_size = 100
        all_embeddings = []
        
        for i in range(0, len(all_chunks), batch_size):
            batch = all_chunks[i:i+batch_size]
            batch_embeddings = embedding_model.encode(batch, show_progress_bar=False)
            all_embeddings.append(batch_embeddings)
            print(f"  Processed {min(i+batch_size, len(all_chunks))}/{len(all_chunks)} chunks")
        
        embeddings = np.vstack(all_embeddings).astype('float32')
        
        # Tạo FAISS index
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings)
        print(f"✓ Created vector store with {len(all_chunks)} chunks from {len(documents)} documents")
    except Exception as e:
        print(f"Error creating vector store: {e}")
        import traceback
        traceback.print_exc()

def search_similar_docs(query, k=None):
    """Tìm kiếm chunks tương tự và trả về thông tin document gốc"""
    if k is None:
        k = RAG_TOP_K
    
    if index is None or len(chunks) == 0:
        return []
    
    try:
        query_embedding = embedding_model.encode([query])
        query_embedding = np.array(query_embedding).astype('float32')
        
        distances, indices = index.search(query_embedding, min(k * 2, len(chunks)))
        
        # Lấy thông tin về chunks và documents gốc
        results = []
        seen_docs = set()
        
        for i in indices[0]:
            if i < len(chunks):
                doc_idx = chunk_to_doc_map[i]
                
                # Tránh trùng lặp document
                if doc_idx not in seen_docs:
                    results.append({
                        'chunk_text': chunks[i],
                        'doc_index': doc_idx,
                        'full_text': documents[doc_idx],
                        'metadata': document_metadata[doc_idx]
                    })
                    seen_docs.add(doc_idx)
                    
                    if len(results) >= k:
                        break
        
        return results
    except Exception as e:
        print(f"Error searching documents: {e}")
        return []

@app.route('/api/upload-documents', methods=['POST'])
def upload_documents():
    """Upload và xử lý documents (text hoặc files)"""
    global documents, document_metadata, chunks, chunk_to_doc_map
    
    try:
        data = request.json
        files_processed_count = 0
        
        # Xử lý text documents
        if 'documents' in data:
            new_docs = data.get('documents', [])
            if new_docs:
                for doc in new_docs:
                    doc_idx = len(documents)
                    documents.append(doc)
                    document_metadata.append({
                        'type': 'text',
                        'source': 'manual_input',
                        'filename': 'Text input',
                        'file_type': 'text'
                    })
                    
                    # Tạo chunks cho document này
                    doc_chunks = create_chunks(doc, chunk_size=1000, overlap=200)
                    for chunk in doc_chunks:
                        chunks.append(chunk)
                        chunk_to_doc_map.append(doc_idx)
        
        # Xử lý file uploads
        if 'files' in data:
            files = data.get('files', [])
            print(f"Received {len(files)} files to process")
            
            for file_info in files:
                filename = file_info.get('filename', 'unknown')
                file_data = file_info.get('data', '')
                
                print(f"\n{'='*60}")
                print(f"Processing file: {filename}")
                print(f"{'='*60}")
                
                try:
                    text = process_file(file_data, filename)
                    
                    if text and len(text.strip()) > 10:  # Ít nhất 10 ký tự
                        doc_idx = len(documents)
                        documents.append(text)
                        
                        # Lưu metadata đầy đủ
                        file_extension = filename.lower().split('.')[-1]
                        document_metadata.append({
                            'type': 'file',
                            'source': filename,
                            'filename': filename,
                            'file_type': file_extension
                        })
                        
                        # Tạo chunks cho document này
                        doc_chunks = create_chunks(text, chunk_size=1000, overlap=200)
                        for chunk in doc_chunks:
                            chunks.append(chunk)
                            chunk_to_doc_map.append(doc_idx)
                        
                        files_processed_count += 1
                        print(f"✓ Successfully processed: {filename} ({len(doc_chunks)} chunks)")
                    else:
                        print(f"✗ Failed to extract sufficient text from: {filename}")
                        if not OCR_AVAILABLE and filename.lower().endswith('.pdf'):
                            print(f"   💡 Tip: This might be a scanned PDF. Install OCR support:")
                            print(f"   pip install pytesseract pdf2image Pillow")
                        
                except Exception as file_error:
                    print(f"✗ Error processing {filename}: {str(file_error)}")
                    import traceback
                    traceback.print_exc()
        
        if chunks:
            create_vector_store(chunks)
        
        print(f"\n{'='*60}")
        print(f"Summary: {len(documents)} documents, {len(chunks)} chunks, {files_processed_count} files processed")
        print(f"{'='*60}\n")
        
        return jsonify({
            'message': 'Documents uploaded successfully',
            'total_documents': len(documents),
            'total_chunks': len(chunks),
            'files_processed': files_processed_count
        })
    
    except Exception as e:
        print(f"Error uploading documents: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/chat', methods=['POST'])
def chat():
    """Xử lý chat với RAG"""
    try:
        data = request.json
        user_message = data.get('message', '')
        
        if not user_message:
            return jsonify({'error': 'No message provided'}), 400
        
        print(f"Received message: {user_message}")
        
        # Tìm kiếm context từ documents
        search_results = search_similar_docs(user_message)
        print(f"Found {len(search_results)} relevant documents")
        
        # Tạo prompt với context
        if search_results:
            context = "\n\n".join([r['chunk_text'] for r in search_results])
            prompt = RAG_PROMPT_TEMPLATE.format(
                context=context,
                question=user_message
            )
        else:
            prompt = NO_CONTEXT_PROMPT.format(question=user_message)
        
        print(f"Calling Gemini API with model: {GEMINI_MODEL}...")
        
        # Gọi Gemini API
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )
        
        # Lấy text từ response
        response_text = response.text if hasattr(response, 'text') else str(response)
        
        print(f"Response received: {response_text[:100]}...")
        
        # Chuẩn bị sources với thông tin đầy đủ
        sources = []
        for result in search_results:
            sources.append({
                'chunk_text': result['chunk_text'],
                'doc_index': result['doc_index'],
                'full_text': result['full_text'],
                'metadata': result['metadata']
            })
        
        return jsonify({
            'response': response_text,
            'sources': sources
        })
    
    except Exception as e:
        print(f"Error in chat: {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Error: {str(e)}'}), 500

@app.route('/api/clear-documents', methods=['POST'])
def clear_documents():
    """Xóa tất cả documents"""
    global documents, document_metadata, embeddings, index, chunks, chunk_to_doc_map
    
    try:
        documents = []
        document_metadata = []
        chunks = []
        chunk_to_doc_map = []
        embeddings = None
        index = None
        
        return jsonify({'message': 'All documents cleared'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/get-documents', methods=['GET'])
def get_documents():
    """Lấy danh sách documents với metadata"""
    try:
        return jsonify({
            'documents': documents,
            'metadata': document_metadata,
            'total': len(documents),
            'total_chunks': len(chunks)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'documents_count': len(documents),
        'chunks_count': len(chunks),
        'api_key_configured': bool(os.getenv('GOOGLE_AI_API_KEY')),
        'ocr_available': OCR_AVAILABLE
    })

if __name__ == '__main__':
    print("=" * 50)
    print("🚀 Starting Gemini RAG Chatbox Backend")
    print("=" * 50)
    print(f"📚 Documents loaded: {len(documents)}")
    print(f"🔑 API Key: {GOOGLE_API_KEY[:10]}...{GOOGLE_API_KEY[-4:] if len(GOOGLE_API_KEY) > 14 else ''}")
    print(f"🤖 Gemini Model: {GEMINI_MODEL}")
    print(f"📊 Embedding Model: {EMBEDDING_MODEL}")
    print(f"🔍 RAG Top-K: {RAG_TOP_K}")
    print(f"📸 OCR Support: {'✓ Available' if OCR_AVAILABLE else '✗ Not available'}")
    print(f"✅ Server ready at: http://127.0.0.1:{FLASK_PORT}")
    print("=" * 50)
    app.run(debug=FLASK_DEBUG, port=FLASK_PORT)