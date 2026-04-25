# NLP Project - EN to FR Machine Translation

## Mục tiêu dự án
Dự án xây dựng hệ thống dịch máy Anh -> Pháp trên bộ dữ liệu Multi30k, sử dụng PyTorch và huấn luyện theo pipeline trong notebook `src/lstm_for_nlp.ipynb`.

Mục tiêu chính:
- Xây dựng pipeline đầy đủ từ tiền xử lý dữ liệu, tạo từ vựng, huấn luyện đến suy diễn.
- So sánh chất lượng bản dịch giữa greedy decoding và beam search.
- Đánh giá khả năng tổng quát hóa của mô hình trên nhiều tập test (Flickr/MSCOCO) bằng BLEU.

## Mô hình (tóm tắt)
Model chính là Seq2Seq với LSTM, gồm:
- Encoder: embedding + LSTM nhiều lớp để biến chuỗi nguồn thành biểu diễn ngữ cảnh theo từng bước thời gian.
- Decoder: nhận token trước đó và trạng thái ẩn để dự đoán token tiếp theo.
- Luong Attention: tính trọng số chú ý trên toàn bộ đầu ra encoder, giúp decoder tập trung vào các từ nguồn quan trọng khi dịch.
- Cơ chế train:
  - Teacher forcing để tăng ổn định giai đoạn đầu.
  - Gradient clipping để hạn chế exploding gradients.
  - ReduceLROnPlateau để tự giảm learning rate khi val loss chững lại.
  - Early stopping + checkpoint để tránh overfitting và hỗ trợ train tiếp.
- Inference: hỗ trợ greedy decoding và beam search (k tùy chỉnh) để cân bằng tốc độ và chất lượng.
- Đánh giá: BLEU score trên các tập test nhằm đo mức độ khớp giữa câu dịch và câu tham chiếu.

## Dataset (tóm tắt)
Dữ liệu dạng cặp câu Anh-Pháp (parallel corpus) theo định dạng mỗi dòng là một câu:
- Train: `train.en`, `train.fr`
- Validation: `val.en`, `val.fr`
- Test:
  - `test_2016_flickr.en`, `test_2016_flickr.fr`
  - `test_2017_flickr.en`, `test_2017_flickr.fr`
  - `test_2017_mscoco.en`, `test_2017_mscoco.fr`
  - `test_2018_flickr.en`, `test_2018_flickr.fr`

Theo notebook hiện tại, dữ liệu được tải từ URL Multi30k và lưu vào đường dẫn chạy `'/kaggle/working/data'`.
Trong repository cũng có bản dữ liệu tại `dataset/Data/`.

## Phân tích nhanh và kết quả

### 1. Phân tích dữ liệu (từ biểu đồ độ dài câu)
![Phân bố độ dài câu](result/Sentence%20length.png)

- Câu tiếng Anh và tiếng Pháp tập trung nhiều ở vùng câu ngắn-trung bình (xấp xỉ 8-15 từ).
- Phân phối có đuôi dài (một số câu rất dài), nên bài toán vẫn có độ khó về phụ thuộc ngữ cảnh dài.
- Phân bố hai ngôn ngữ khá tương đồng, thuận lợi cho huấn luyện mô hình seq2seq.

### 2. Phân tích huấn luyện (train/validation loss)
![Training and Validation Loss](result/Training%20and%20validation%20loss.png)

- Train loss giảm đều theo epoch.
- Validation loss giảm nhanh giai đoạn đầu rồi chững quanh khoảng 3.7, cho thấy mô hình học được nhưng bắt đầu có khoảng cách train-val.
- Xu hướng này phù hợp với việc dùng early stopping, scheduler giảm learning rate và checkpoint trong notebook.

### 3. Đánh giá ngắn gọn theo BLEU
Điểm BLEU bên dưới được lấy từ output đã lưu trong notebook (đánh giá từng tập test, giới hạn 2000 mẫu/tập):

- Flickr 2016: 46.29
- Flickr 2017: 34.86
- Flickr 2018: 22.78
- MSCOCO 2017: 23.54
- Trung bình: 31.87

Nhận xét ngắn: mô hình đạt kết quả tốt hơn trên Flickr 2016/2017, giảm rõ trên Flickr 2018 và MSCOCO 2017, cho thấy khả năng tổng quát hóa giữa các tập chưa đồng đều.

## Cấu trúc thư mục chính
- `src/lstm_for_nlp.ipynb`: notebook tiền xử lý, huấn luyện, suy diễn, đánh giá.
- `dataset/Data/`: các tệp train/val/test Anh-Pháp.
- `pdf/`: tài liệu bổ sung (nếu có).

## Cách chạy nhanh
Mở notebook `src/lstm_for_nlp.ipynb` và chạy lần lượt các cell:
1. Cài đặt/kiểm tra thư viện.
2. Nạp và tiền xử lý dữ liệu.
3. Huấn luyện model.
4. Thử nghiệm dịch và đánh giá BLEU.

Lưu ý: notebook đang viết theo môi trường Kaggle (`/kaggle/working/...`, `!pip`, `wget`).
