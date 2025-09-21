# /chatbotAI/app/api/chat_api.py
from flask import Blueprint, request, jsonify, current_app, session
import pandas as pd
from app.services import ai_service, google_sheets_service as gs
import datetime

chat_bp = Blueprint('chat_api', __name__)

# ✅ HÃY CHẮC CHẮN DÒNG NÀY ĐÚNG LÀ '/chat/ask'

@chat_bp.route('/ask', methods=['POST'])
def ask_controller():
    # Lấy dữ liệu chung từ application context
    sheet_data_df = current_app.initial_sheet_data
    document_embeddings = current_app.document_embeddings
    
    data = request.get_json()
    user_message = data.get('question', '').strip()
    
    # --- LOGIC NÂNG CẤP ---
    
    # 1. Luôn phân loại ý định của người dùng trước tiên
    intent = ai_service.classify_intent(user_message)
    current_state = session.get('state', 'INITIAL')
    bot_answer = ''

    # 2. Xử lý các ý định có tính "RESET" hoặc trả lời ngay
    # Các intent này sẽ phá vỡ quy trình hỏi đáp cũ và bắt đầu lại
    if intent in ['greeting', 'identity_query', 'canceling','guided_lookup']:
        session.clear() # Xóa phiên cũ để bắt đầu lại
        if intent in ['greeting', 'guided_lookup']:
            bot_answer = ai_service.generate_conversational_reply('ask_name')
            session['state'] = 'AWAITING_NAME'
        elif intent == 'identity_query':
            bot_answer = ai_service.generate_conversational_reply('identity')
        elif intent == 'canceling':
            bot_answer = ai_service.generate_conversational_reply('cancel')
        return jsonify({'answer': bot_answer})

    # 3. Nếu không phải là intent RESET, tiếp tục quy trình hội thoại cũ (nếu có)
    if current_state == 'AWAITING_NAME':
        session['user_name'] = user_message
        bot_answer = f'Cảm ơn bạn {user_message}. Số điện thoại của bạn là gì?'
        session['state'] = 'AWAITING_PHONE'

    elif current_state == 'AWAITING_PHONE':
        session['user_phone'] = user_message
        bot_answer = 'Cảm ơn bạn. Bây giờ, vui lòng cung cấp mật khẩu để tra cứu thông tin.'
        session['state'] = 'AWAITING_PASSWORD'
        session['password_attempts'] = 0

    elif current_state == 'AWAITING_PASSWORD':
        session['password_attempts'] += 1
        entered_password = user_message
        found_data = gs.get_data_by_password(entered_password)

        if found_data:
            df_found = pd.DataFrame([found_data])
            bot_answer = ai_service.generate_final_answer("Cung cấp thông tin chi tiết", df_found)
            # Log và clear session
            gs.log_chat_history([
                datetime.datetime.now().strftime("%Y%m%d%H%M%S%f"), datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                session.get('user_name', 'N/A'), session.get('user_phone', 'N/A'),
                f"Tra cứu thành công với mật khẩu: {entered_password}", bot_answer
            ])
            session.clear()
        else:
            if session['password_attempts'] >= 3:
                bot_answer = 'Bạn đã nhập sai mật khẩu 3 lần. Phiên tra cứu đã được đặt lại.'
                session.clear()
            else:
                attempts_left = 3 - session['password_attempts']
                bot_answer = f'Mật khẩu không chính xác. Bạn còn {attempts_left} lần thử.'

    # 4. Nếu không có trạng thái cũ và là câu hỏi kiến thức -> tra cứu trực tiếp
    elif current_state == 'INITIAL' and intent == 'knowledge_query':
        relevant_data = ai_service.find_relevant_data_semantic(user_message, sheet_data_df.copy(), document_embeddings)

        if relevant_data.empty:
            bot_answer = "Xin lỗi, tôi không tìm thấy thông tin nào phù hợp với câu hỏi của bạn."
        else:
            password_value = relevant_data.iloc[0].get('Mật khẩu', '')
            if pd.isna(password_value) or str(password_value).strip() == '':
                bot_answer = ai_service.generate_final_answer(user_message, relevant_data)
            else:
                bot_answer = "Tôi đã tìm thấy thông tin liên quan, nhưng nội dung này cần mật khẩu để xem. Vui lòng cung cấp mật khẩu."
                session['state'] = 'AWAITING_PASSWORD'
                # Lưu thông tin cần thiết để sử dụng sau khi có mật khẩu
                session['correct_password'] = str(password_value).strip()
                session['original_question'] = user_message
                session['relevant_data_json'] = relevant_data.to_json()
                session['password_attempts'] = 0

    else:
        bot_answer = "Xin lỗi, tôi chưa hiểu ý của bạn hoặc đang có lỗi xảy ra. Bạn có thể bắt đầu lại bằng cách chào hỏi không?"

    return jsonify({'answer': bot_answer})




@chat_bp.route('/history-chat', methods=['GET'])
def get_log_chat():
    """Endpoint để lấy toàn bộ lịch sử trò chuyện."""
    history_data = gs.get_chat_history_data()

    if history_data is not None:
        # Nếu lấy dữ liệu thành công (kể cả là danh sách rỗng), trả về dữ liệu đó
        return jsonify(history_data), 200
    else:
        # Nếu có lỗi xảy ra trong service, trả về lỗi 500
        return jsonify({'error': 'Lấy lịch sử chat thất bại từ máy chủ.'}), 500
    
@chat_bp.route('/history-chat-detail', methods=['GET'])
def get_log_chat_detail():
    """
    Endpoint để lấy chi tiết một mục lịch sử trò chuyện dựa vào ID.
    ID được truyền qua query parameter, ví dụ: /history-chat-detail?id=20240903175246123456
    """
    # Lấy chat_id từ query parameters của URL
    chat_id = request.args.get('id')

    # Kiểm tra xem client có cung cấp id hay không
    if not chat_id:
        return jsonify({'error': 'Vui lòng cung cấp "id" của lịch sử chat.'}), 400

    # Gọi service để lấy chi tiết
    chat_detail = gs.get_chat_history_detail_by_id(chat_id)

    # Xử lý kết quả trả về từ service
    if chat_detail:
        # Nếu tìm thấy, trả về dữ liệu với status code 200 OK
        return jsonify(chat_detail), 200
    else:
        # Nếu không tìm thấy, trả về lỗi 404 Not Found
        return jsonify({'error': f'Không tìm thấy lịch sử chat với ID: {chat_id}'}), 404

