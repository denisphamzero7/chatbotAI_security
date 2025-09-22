# /chatbotAI/app/services/ai_service.py
import pandas as pd
from config import Config
import time
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# --- CONFIG & MODEL INITIALIZATION ---
api_key = Config.GEMINI_API_KEY
genai.configure(api_key=api_key)

print("Đang tải model embedding 'bkai-foundation-models/vietnamese-bi-encoder'...")
embedding_model = SentenceTransformer('bkai-foundation-models/vietnamese-bi-encoder')
print("Model embedding đã tải xong!")

gemini_model = genai.GenerativeModel('gemini-1.5-flash')
print("Model Gemini đã sẵn sàng!")

def classify_intent(question):
    """
    Sử dụng Gemini để phân loại ý định của người dùng.
    """
    prompt = f"""
    Bạn là một hệ thống phân loại ý định. Dựa vào câu hỏi của người dùng, hãy phân loại nó vào MỘT trong các loại sau:
    - 'greeting': Người dùng đang chào hỏi, muốn bắt đầu một phiên tra cứu có hướng dẫn.
    - 'identity_query': Người dùng đang hỏi về bạn là ai, bạn làm được gì.
    - 'knowledge_query': Người dùng đang hỏi một câu hỏi cụ thể cần tra cứu trong cơ sở dữ liệu kiến thức.
    - 'canceling': Người dùng muốn hủy bỏ hoặc dừng lại.

    Ví dụ:
    Câu hỏi: "xin chào", "chào shop" -> Ý định: greeting
    Câu hỏi: "bạn là ai?" -> Ý định: identity_query
    Câu hỏi: "Thủ tục gia hạn giấy phép lao động cần những gì?" -> Ý định: knowledge_query
    Câu hỏi: "thôi bỏ qua đi", "cảm ơn" -> Ý định: canceling
    ---
    Bây giờ, hãy phân loại câu hỏi sau (chỉ trả về nhãn ý định):
    Câu hỏi: "{question}"
    Ý định:
    """
    try:
        response = gemini_model.generate_content(prompt)
        intent = response.text.strip().lower().replace("'", "")
        print(f"--- [INTENT] Gemini đã phân loại ý định là: '{intent}' ---")
        return intent
    except Exception as e:
        print(f"Lỗi khi phân loại ý định: {e}")
        return 'knowledge_query' # Mặc định là câu hỏi tra cứu nếu có lỗi

def find_relevant_data_semantic(question, dataframe, document_embeddings, max_rows=1):
    """
    Hàm nền tảng: Tìm các hàng dữ liệu có ngữ nghĩa gần nhất với câu hỏi.
    """
    if dataframe.empty or document_embeddings is None:
        return pd.DataFrame()
    question_embedding = embedding_model.encode([question])[0]
    similarities = cosine_similarity([question_embedding], document_embeddings)[0]
    
    dataframe['similarity'] = similarities
    # Lọc ra những kết quả có độ tương đồng > 0.5 để tránh kết quả quá nhiễu
    relevant_df = dataframe[dataframe['similarity'] > 0.5].sort_values(by='similarity', ascending=False).head(max_rows)
    return relevant_df.drop(columns=['similarity'])


def generate_final_answer(question, relevant_data):
    """
    Tạo câu trả lời cuối cùng bằng Gemini sau khi đã có dữ liệu.
    """
    if relevant_data is None or relevant_data.empty:
      return "Dữ liệu được cung cấp không đủ để trả lời câu hỏi này."

    data_string = relevant_data.to_csv(index=False)
    
    prompt = f"""
    **Bối cảnh:** Bạn là một trợ lý AI chuyên nghiệp, nhiệm vụ của bạn là trả lời câu hỏi của người dùng một cách chính xác dựa DUY NHẤT vào dữ liệu được cung cấp.
    ---
    **Dữ liệu cung cấp (đã được xác thực):**
    {data_string}
    ---
    **Yêu cầu:**
    Dựa vào "Dữ liệu cung cấp", hãy soạn câu trả lời cho câu hỏi sau: `"{question}"`
    ---
    **Quy tắc bắt buộc:**
    1.  **Phạm vi:** Tuyệt đối không suy diễn hoặc dùng kiến thức bên ngoài.
    2.  **Trích dẫn:** Nếu có cột 'Số hiệu văn bản' và 'Link văn bản', hãy đính kèm nguồn theo định dạng: `(Nguồn: [Số hiệu văn bản] - tham khảo tại [Link văn bản])`.
    3.  **Văn phong:** Chuyên nghiệp, thân thiện. Trình bày các ý chính bằng gạch đầu dòng (-).
    4.  **Câu kết:** Luôn kết thúc bằng câu: `Hy vọng những thông tin trên hữu ích cho bạn!`
    """
    
    try:
        response = gemini_model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        print(f"Lỗi khi gọi Gemini API: {e}")
        return "Đã có lỗi xảy ra khi kết nối tới dịch vụ AI của Google."