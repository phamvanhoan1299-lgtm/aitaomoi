# python.py

import streamlit as st
import pandas as pd
from google import genai
from google.genai.errors import APIError

# --- Cấu hình Trang Streamlit ---
st.set_page_config(
    page_title="App Phân Tích Báo Cáo Tài Chính",
    layout="wide"
)

st.title("Ứng dụng Phân Tích Báo Cáo Tài Chính 📊")

# --- Hàm tính toán chính (Sử dụng Caching để Tối ưu hiệu suất) ---
@st.cache_data
def process_financial_data(df):
    """Thực hiện các phép tính Tăng trưởng và Tỷ trọng."""
    
    # Đảm bảo các giá trị là số để tính toán
    numeric_cols = ['Năm trước', 'Năm sau']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    # 1. Tính Tốc độ Tăng trưởng
    # Dùng .replace(0, 1e-9) cho Series Pandas để tránh lỗi chia cho 0
    df['Tốc độ tăng trưởng (%)'] = (
        (df['Năm sau'] - df['Năm trước']) / df['Năm trước'].replace(0, 1e-9)
    ) * 100

    # 2. Tính Tỷ trọng theo Tổng Tài sản
    # Lọc chỉ tiêu "TỔNG CỘNG TÀI SẢN"
    tong_tai_san_row = df[df['Chỉ tiêu'].str.contains('TỔNG CỘNG TÀI SẢN', case=False, na=False)]
    
    if tong_tai_san_row.empty:
        raise ValueError("Không tìm thấy chỉ tiêu 'TỔNG CỘNG TÀI SẢN'.")

    tong_tai_san_N_1 = tong_tai_san_row['Năm trước'].iloc[0]
    tong_tai_san_N = tong_tai_san_row['Năm sau'].iloc[0]

    # ******************************* PHẦN SỬA LỖI BẮT ĐẦU *******************************
    # Lỗi xảy ra khi dùng .replace() trên giá trị đơn lẻ (numpy.int64).
    # Sử dụng điều kiện ternary để xử lý giá trị 0 thủ công cho mẫu số.
    
    divisor_N_1 = tong_tai_san_N_1 if tong_tai_san_N_1 != 0 else 1e-9
    divisor_N = tong_tai_san_N if tong_tai_san_N != 0 else 1e-9

    # Tính tỷ trọng với mẫu số đã được xử lý
    df['Tỷ trọng Năm trước (%)'] = (df['Năm trước'] / divisor_N_1) * 100
    df['Tỷ trọng Năm sau (%)'] = (df['Năm sau'] / divisor_N) * 100
    # ******************************* PHẦN SỬA LỖI KẾT THÚC *******************************
    
    return df

# --- Hàm gọi API Gemini cho Nhận xét Tự động (Chức năng 5) ---
def get_ai_analysis(data_for_ai, api_key):
    """Gửi dữ liệu phân tích đến Gemini API và nhận nhận xét."""
    try:
        client = genai.Client(api_key=api_key)
        model_name = 'gemini-2.5-flash'  

        prompt = f"""
        Bạn là một chuyên gia phân tích tài chính chuyên nghiệp. Dựa trên các chỉ số tài chính sau, hãy đưa ra một nhận xét khách quan, ngắn gọn (khoảng 3-4 đoạn) về tình hình tài chính của doanh nghiệp. Đánh giá tập trung vào tốc độ tăng trưởng, thay đổi cơ cấu tài sản và khả năng thanh toán hiện hành.
        
        Dữ liệu thô và chỉ số:
        {data_for_ai}
        """

        response = client.models.generate_content(
            model=model_name,
            contents=prompt
        )
        return response.text

    except APIError as e:
        return f"Lỗi gọi Gemini API: Vui lòng kiểm tra Khóa API hoặc giới hạn sử dụng. Chi tiết lỗi: {e}"
    except KeyError:
        return "Lỗi: Không tìm thấy Khóa API 'GEMINI_API_KEY'. Vui lòng kiểm tra cấu hình Secrets trên Streamlit Cloud."
    except Exception as e:
        return f"Đã xảy ra lỗi không xác định: {e}"


# =========================================================================
# --- CHỨC NĂNG MỚI: KHUNG CHAT HỎI ĐÁP TƯƠNG TÁC (CHỨC NĂNG 6) ---
# =========================================================================

def chat_with_gemini(processed_data_markdown, api_key, prompt):
    """Khởi tạo hoặc tiếp tục phiên chat với Gemini, sử dụng dữ liệu phân tích làm ngữ cảnh."""
    
    # 1. Khởi tạo/Lấy đối tượng Chat
    try:
        # Lấy hoặc khởi tạo client và đối tượng chat trong session state
        if 'gemini_client' not in st.session_state:
            st.session_state['gemini_client'] = genai.Client(api_key=api_key)
            
        if 'chat_session' not in st.session_state:
            # Thiết lập vai trò hệ thống và ngữ cảnh ban đầu
            system_instruction = (
                "Bạn là một chuyên gia phân tích tài chính và tư vấn đầu tư. "
                "Hãy trả lời các câu hỏi dựa trên dữ liệu Báo cáo Tài chính đã được xử lý dưới đây. "
                "Nếu câu hỏi không liên quan đến dữ liệu này, hãy trả lời với tư cách là một chuyên gia tài chính thông thường. "
                "Dữ liệu phân tích đã được cung cấp cho bạn:\n\n"
                f"***DỮ LIỆU TÀI CHÍNH ĐÃ XỬ LÝ:\n{processed_data_markdown}***"
            )
            
            st.session_state['chat_session'] = st.session_state['gemini_client'].chats.create(
                model='gemini-2.5-flash',
                config={"system_instruction": system_instruction}
            )

        # 2. Gửi tin nhắn và nhận phản hồi
        response = st.session_state['chat_session'].send_message(prompt)
        return response.text

    except APIError as e:
        return f"Lỗi gọi Gemini API: Vui lòng kiểm tra Khóa API hoặc giới hạn sử dụng. Chi tiết lỗi: {e}"
    except Exception as e:
        return f"Đã xảy ra lỗi không xác định trong quá trình chat: {e}"

# =========================================================================

# --- Chức năng 1: Tải File ---
uploaded_file = st.file_uploader(
    "1. Tải file Excel Báo cáo Tài chính (Chỉ tiêu | Năm trước | Năm sau)",
    type=['xlsx', 'xls']
)

# Khởi tạo lịch sử chat nếu chưa có
if "messages" not in st.session_state:
    st.session_state.messages = []

if uploaded_file is not None:
    try:
        df_raw = pd.read_excel(uploaded_file)
        
        # Tiền xử lý: Đảm bảo chỉ có 3 cột quan trọng
        df_raw.columns = ['Chỉ tiêu', 'Năm trước', 'Năm sau']
        
        # Xử lý dữ liệu
        df_processed = process_financial_data(df_raw.copy())

        if df_processed is not None:
            
            # Lưu dữ liệu phân tích dưới dạng Markdown để dùng làm ngữ cảnh cho AI
            data_for_ai_markdown = df_processed.to_markdown(index=False)
            
            # --- Chức năng 2 & 3: Hiển thị Kết quả ---
            st.subheader("2. Tốc độ Tăng trưởng & 3. Tỷ trọng Cơ cấu Tài sản")
            st.dataframe(df_processed.style.format({
                'Năm trước': '{:,.0f}',
                'Năm sau': '{:,.0f}',
                'Tốc độ tăng trưởng (%)': '{:.2f}%',
                'Tỷ trọng Năm trước (%)': '{:.2f}%',
                'Tỷ trọng Năm sau (%)': '{:.2f}%'
            }), use_container_width=True)
            
            # --- Chức năng 4: Tính Chỉ số Tài chính ---
            st.subheader("4. Các Chỉ số Tài chính Cơ bản")
            
            try:
                # Lấy Tài sản ngắn hạn và Nợ ngắn hạn
                tsnh_n = df_processed[df_processed['Chỉ tiêu'].str.contains('TÀI SẢN NGẮN HẠN', case=False, na=False)]['Năm sau'].iloc[0]
                tsnh_n_1 = df_processed[df_processed['Chỉ tiêu'].str.contains('TÀI SẢN NGẮN HẠN', case=False, na=False)]['Năm trước'].iloc[0]
                no_ngan_han_N = df_processed[df_processed['Chỉ tiêu'].str.contains('NỢ NGẮN HẠN', case=False, na=False)]['Năm sau'].iloc[0]  
                no_ngan_han_N_1 = df_processed[df_processed['Chỉ tiêu'].str.contains('NỢ NGẮN HẠN', case=False, na=False)]['Năm trước'].iloc[0]

                # Tính toán, tránh chia cho 0
                thanh_toan_hien_hanh_N = tsnh_n / no_ngan_han_N if no_ngan_han_N != 0 else float('inf')
                thanh_toan_hien_hanh_N_1 = tsnh_n_1 / no_ngan_han_N_1 if no_ngan_han_N_1 != 0 else float('inf')
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric(
                        label="Chỉ số Thanh toán Hiện hành (Năm trước)",
                        value=f"{thanh_toan_hien_hanh_N_1:.2f} lần"
                    )
                with col2:
                    st.metric(
                        label="Chỉ số Thanh toán Hiện hành (Năm sau)",
                        value=f"{thanh_toan_hien_hanh_N:.2f} lần",
                        delta=f"{thanh_toan_hien_hanh_N - thanh_toan_hien_hanh_N_1:.2f}"
                    )
            except IndexError:
                 st.warning("Thiếu chỉ tiêu 'TÀI SẢN NGẮN HẠN' hoặc 'NỢ NGẮN HẠN' để tính chỉ số.")
                 thanh_toan_hien_hanh_N = "N/A" # Dùng để tránh lỗi ở Chức năng 5
                 thanh_toan_hien_hanh_N_1 = "N/A"
            except ZeroDivisionError:
                st.warning("Nợ Ngắn Hạn bằng 0, Chỉ số Thanh toán Hiện hành là vô hạn (Inf).")
                thanh_toan_hien_hanh_N = "Inf"
                thanh_toan_hien_hanh_N_1 = "Inf"

            
            # --- Chức năng 5: Nhận xét AI ---
            st.subheader("5. Nhận xét Tình hình Tài chính (AI)")
            
            # Chuẩn bị dữ liệu đầy đủ hơn để gửi cho AI (Bổ sung chỉ số)
            data_for_ai = pd.DataFrame({
                'Chỉ tiêu': [
                    'Toàn bộ Bảng phân tích (dữ liệu thô)', 
                    'Thanh toán hiện hành (N-1)', 
                    'Thanh toán hiện hành (N)'
                ],
                'Giá trị': [
                    data_for_ai_markdown, # Dữ liệu đã xử lý
                    f"{thanh_toan_hien_hanh_N_1}", 
                    f"{thanh_toan_hien_hanh_N}"
                ]
            }).to_markdown(index=False) 

            api_key = st.secrets.get("GEMINI_API_KEY")  
            
            if st.button("Yêu cầu AI Phân tích"):
                if api_key:
                    with st.spinner('Đang gửi dữ liệu và chờ Gemini phân tích...'):
                        ai_result = get_ai_analysis(data_for_ai, api_key)
                    st.markdown("**Kết quả Phân tích từ Gemini AI:**")
                    st.info(ai_result)
                else:
                    st.error("Lỗi: Không tìm thấy Khóa API. Vui lòng cấu hình Khóa 'GEMINI_API_KEY' trong Streamlit Secrets.")

            # --- Ngăn cách các chức năng ---
            st.markdown("---") 

            # =========================================================================
            # --- CHỨC NĂNG 6: KHUNG CHAT HỎI ĐÁP TƯƠNG TÁC ---
            # =========================================================================
            st.subheader("6. Chat Hỏi đáp chuyên sâu với Chuyên gia AI 💬")
            
            if not api_key:
                st.warning("Vui lòng cấu hình Khóa 'GEMINI_API_KEY' để sử dụng chức năng Chat.")
            else:
                # 1. Hiển thị lịch sử chat
                for message in st.session_state.messages:
                    with st.chat_message(message["role"]):
                        st.markdown(message["content"])

                # 2. Xử lý input từ người dùng
                if prompt := st.chat_input("Hỏi AI về dữ liệu tài chính hoặc kiến thức liên quan..."):
                    
                    # Thêm tin nhắn người dùng vào lịch sử
                    st.session_state.messages.append({"role": "user", "content": prompt})
                    with st.chat_message("user"):
                        st.markdown(prompt)

                    # Gửi tin nhắn đến Gemini và nhận phản hồi
                    with st.chat_message("assistant"):
                        with st.spinner("Đang suy nghĩ..."):
                            # Gọi hàm chat_with_gemini mới
                            full_response = chat_with_gemini(data_for_ai_markdown, api_key, prompt)
                            st.markdown(full_response)
                            
                    # Thêm phản hồi của AI vào lịch sử
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
                    
    except ValueError as ve:
        st.error(f"Lỗi cấu trúc dữ liệu: {ve}")
        # Xóa session state để buộc khởi tạo lại chat nếu file khác được tải lên
        if 'chat_session' in st.session_state:
             del st.session_state['chat_session']
    except Exception as e:
        st.error(f"Có lỗi xảy ra khi đọc hoặc xử lý file: {e}. Vui lòng kiểm tra định dạng file.")
        if 'chat_session' in st.session_state:
             del st.session_state['chat_session']

else:
    st.info("Vui lòng tải lên file Excel để bắt đầu phân tích và mở khóa chức năng Chat AI.")
    # Đảm bảo xóa phiên chat cũ nếu người dùng chưa tải file
    if 'chat_session' in st.session_state:
        del st.session_state['chat_session']
        st.session_state.messages = []
