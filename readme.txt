HƯỚNG DẪN CÀI ĐẶT VÀ THỰC THI DỰ ÁN

Tài liệu này hướng dẫn chi tiết cách cài đặt môi trường, xử lý dữ liệu và chạy ứng dụng Dashboard phân tích âm nhạc.

1. TỔNG QUAN
-------------------------
Dự án bao gồm 2 thành phần chính:
- Tien_Xu_Ly_Du_Lieu.ipynb: Notebook Python dùng để tiền xử lý dữ liệu thô, trích xuất từ khóa, phân cụm và tạo data embedding.
- app.py: Ứng dụng web (Streamlit) hiển thị kết quả phân tích.

2. YÊU CẦU HỆ THỐNG VÀ THƯ VIỆN
-------------------------
A. Yêu cầu:
- Python 3.8 trở lên.

B. Cài đặt thư viện:
Mở Terminal hoặc Command Prompt và chạy lệnh sau để cài đặt tất cả các thư viện cần thiết:

pip install pandas numpy polars beautifulsoup4 regex underthesea tqdm sentence-transformers umap-learn hdbscan streamlit plotly faiss-cpu pyvis pyarrow

3. DỮ LIỆU ĐẦU VÀO (INPUT)
-------------------------
A. Cho file `Tien_Xu_Ly_Du_Lieu.ipynb`:
Để chạy được notebook này, bạn cần chuẩn bị 2 file dữ liệu nguồn:
1. `final_dataset_v2_fillyear.csv`: File chứa dữ liệu bài hát thô (Columns: title, lyrics, year, v.v.).
2. `vietnamese-stopwords (1).txt`: File chứa danh sách từ dừng (stopwords) tiếng Việt để lọc nhiễu.

*Lưu ý quan trọng*: Trong code hiện tại, các đường dẫn file đang để là đường dẫn tuyệt đối (ví dụ: `/content/...`). Bạn cần mở file .ipynb và tìm đến các dòng đọc file để sửa lại đường dẫn trỏ đúng tới nơi bạn lưu file trên máy tính.

B. Cho file `app.py`:
File `app.py` KHÔNG chạy trực tiếp từ dữ liệu thô mà chạy từ các dữ liệu ĐÃ QUA XỬ LÝ (output của notebook).
Các file bắt buộc phải có để chạy app (xem chi tiết ở phần 4):
- processed_lyrics_with_meaningful_symbols.parquet
- symbol_umap_cluster.parquet
- symbol_to_cluster_map.parquet
- symbol_embeddings.npy

4. QUY TRÌNH THỰC THI
-------------------------

BƯỚC 1: Xử lý dữ liệu với Notebook
1. Mở file `Tien_Xu_Ly_Du_Lieu.ipynb` bằng Jupyter Notebook hoặc VS Code.
2. Cập nhật đường dẫn tới file csv và file stopwords (như mục 3A).
3. Chạy lần lượt các cell (Run All).
4. Sau khi chạy xong, notebook sẽ sinh ra các file kết quả (.parquet, .npy).

BƯỚC 2: Chuẩn bị thư mục dữ liệu cho `app.py`
Ứng dụng `app.py` yêu cầu cấu trúc thư mục cụ thể để đọc dữ liệu. Bạn hãy tạo các thư mục và copy file kết quả từ Bước 1 vào đúng vị trí sau:

Thư mục gốc (chứa app.py)/
├── data/
│   └── processed_lyrics_with_meaningful_symbols.parquet
│
├── data2/
│   ├── symbol_umap_cluster.parquet
│   ├── symbol_to_cluster_map.parquet
│   └── symbol_embeddings.npy
│
├── utils/
│   ├── graph.py
│   └── ... (các file tiện ích khác)
│
└── app.py

*Lưu ý*: Hãy đảm bảo tên file và đường dẫn chính xác tuyệt đối, nếu không `app.py` sẽ báo lỗi không tìm thấy file.

BƯỚC 3: Chạy ứng dụng
1. Mở Terminal tại thư mục chứa file `app.py`.
2. Chạy lệnh:
   streamlit run app.py

3. Trình duyệt sẽ tự động mở trang Dashboard (thường là http://localhost:8501).

5. XỬ LÝ SỰ CỐ THƯỜNG GẶP
-------------------------
- Lỗi "FileNotFoundError": Kiểm tra lại xem bạn đã tạo đúng thư mục `data` và `data2` và copy đủ các file vào đó chưa.
- Lỗi thiếu thư viện: Chạy lại lệnh pip install ở phần 2.
- Lỗi FAISS: Nếu cài `faiss-cpu` gặp lỗi trên Windows, hãy thử cài `pip install faiss-cpu --no-cache-dir`.
