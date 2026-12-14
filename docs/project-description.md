# Mô tả Đề tài — Phân tích Bố cục Tài liệu với YOLOv8

**Môn học:** Đồ án Tổng hợp — Hướng Trí tuệ Nhân tạo (`CO3101`) | **Nhóm 4**  
**Giảng viên hướng dẫn:** TS. Trần Tuấn Anh, ThS. Mai Xuân Toàn, ThS. Trần Hồng Tài  
**Thành viên:** Trần Chuyên Chính (`2410408`), Nguyễn Nhật Quang Anh (`2410119`), Nguyễn Hữu Khánh (`2411524`)

## 1. Giới thiệu bài toán
Phân tích bố cục tài liệu (*Document Layout Analysis*) là bước tiền xử lý thị giác nhằm xác định vị trí và phân loại các thành phần cấu trúc trên trang tài liệu trước khi đưa vào OCR hoặc trích xuất thông tin. Thay vì các phương pháp dựa trên luật thủ công dễ hỏng trước bố cục đa cột và ảnh scan chất lượng kém, đề tài mô hình hóa bài toán dưới dạng phát hiện đối tượng từ ảnh trang tài liệu để định vị 5 lớp chuẩn PubLayNet: `Text`, `Title`, `List`, `Table`, và `Figure`.

## 2. Cách giải quyết của nhóm
1. **Dữ liệu không rò rỉ theo bài báo:** Sử dụng tập con **PubLayNet** (20,000 trang huấn luyện, 2,010 trang kiểm định, 990 trang kiểm thử). Toàn bộ quá trình chia tập được gom nhóm theo mã bài báo (`PMC ID`) và phân tầng theo lớp hiếm để đảm bảo không có bài báo nào bị trùng giữa các tập, sau đó làm sạch nhãn và chuyển sang định dạng YOLO.
2. **Mô hình YOLOv8s:** Lựa chọn kiến trúc một giai đoạn không dùng anchor (**YOLOv8s**, tiền huấn luyện trên COCO, đầu vào `640×640`) nhằm cân bằng giữa độ chính xác định vị các vùng bố cục đa dạng kích thước và tốc độ suy luận thời gian thực.
3. **Thí nghiệm đối chứng A/B về tăng cường dữ liệu cấp điểm ảnh:** Do bố cục tài liệu có cấu trúc cột thẳng đứng nghiêm ngặt, nhóm tắt toàn bộ biến đổi hình học/mosaic mặc định và huấn luyện song song hai phiên bản giữ nguyên mọi siêu tham số trên Kaggle Dual-T4:
   - **Run A (Baseline):** Huấn luyện trên ảnh sạch, không thêm nhiễu.
   - **Run B (Pixel-Aug):** Áp dụng 6 phép nhiễu cấp điểm ảnh (*blur, motion blur, Gaussian/ISO noise, brightness/contrast, JPEG compression*) mô phỏng tài liệu scan/chụp ảnh thực tế.
4. **Đánh giá toàn diện và phân tích lỗi:** Kiểm thử cả hai mô hình trên tập Test sạch và 7 bộ Test nhiễu ngoại tuyến xác định, kết hợp trực quan hóa dự đoán và phân tích lỗi.

## 3. Kết quả nổi bật
- **Hiệu năng trên ảnh sạch:** Đạt **0.9646 mAP@0.5** và **0.8969 mAP@0.5:0.95** (`Run B`, tốc độ `1.7 ms/ảnh` trên GPU T4), đồng thời cải thiện lớp hiếm `List` thêm `+2.84% AP50-95`.
- **Độ bền trước nhiễu tài liệu scan:** Trong khi `Run A` sụp đổ mạnh khi ảnh bị mờ hoặc thay đổi độ sáng/nhiễu scan tổng hợp (giảm trung bình `-0.1537 mAP@0.5:0.95`), `Run B` giữ vững độ chính xác gần như nguyên vẹn (chỉ giảm trung bình `-0.0089`, vượt `Run A` hơn `+42` điểm trên `blur` và `combined_scan`).

*(Chi tiết kỹ thuật, số liệu thực nghiệm và phân tích lỗi đầy đủ xem tại `reports/main.pdf` và `experiments.md`.)*
