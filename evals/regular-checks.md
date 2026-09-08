# Level 1, Step 3 — Run & Track Your Tests Regularly

Goal: sau mỗi thay đổi, biết hành vi đã thống nhất có còn đúng và kết quả thuộc code/tests nào.

## Nhịp thực hành

1. Trước khi sửa, chạy `make check` để có mốc so sánh.
2. Sửa một hành vi và chạy lại `make check`. Đọc ca lỗi, không chỉ tổng số pass. Nếu sửa tests, xem hash tests: bộ đo cũng đã thay đổi.
3. Khi sửa retrieval, chunking, embedding hoặc tham số truy xuất, chạy thêm `make eval-retrieval`. Đối chiếu từng câu với mốc trước cùng dataset/corpus/config. Cấu hình thay đổi phải được coi là biến của thí nghiệm.
4. Khi sửa prompt/generation, test logic chưa đủ: cần lượt sinh câu trả lời và chấm riêng. Hai lệnh trên không gọi GPT.

Hiện chạy theo thay đổi, chưa đặt lịch tự động hay CI. Chỉ thêm lịch khi có dữ liệu/corpus cập nhật định kỳ hoặc nhịp làm việc cần nó.

## Đọc kết quả

`make check` tạo thư mục `evals/runs/<UTC>-tests/` gồm:

- `pytest.txt`: đầu ra dễ đọc, có tên và chi tiết test lỗi.
- `junit.xml`: kết quả từng test cho công cụ đọc/so sánh.
- `tests.json`: thời gian, câu lệnh, trạng thái, mã thoát, commit, trạng thái Git có thay đổi, hash các file code/tests/cấu hình dự án và phiên bản Python/packages.

Lệnh giữ mã thoát của pytest: lỗi test làm lệnh thất bại và vẫn lưu báo cáo. Nếu tiến trình bị ngắt trước khi xong, trạng thái có thể còn `running`; không coi đó là pass.

`make eval-retrieval` lưu `retrieval.json` như trước, thêm metadata phiên bản. Vẫn lưu top-k, ngưỡng, hash dataset/corpus và index manifest. Dùng embedding đã có trong cache; thiếu cache sẽ báo lỗi ở chế độ offline.

Metadata dùng danh sách file cho phép, không đọc/lưu `.env` hay giá trị API key. Hash code giúp phát hiện cả sửa đổi chưa commit; nó không thay thế bản lưu code trong Git. Báo cáo không phải snapshot đủ để tự phục hồi môi trường hoặc source. Chưa có dashboard so sánh tự động: mở hai báo cáo và đối chiếu từng test/case. Báo cáo cũ chưa có hash code được giữ nguyên, không gán ngược phiên bản hiện tại.

## Điều cần tự rút ra

Test logic pass cho biết các assertion đang kiểm tra còn đúng. Chất lượng câu trả lời cần eval trên dữ liệu và nhãn thích hợp. Ví dụ [lượt sửa dedup](runs/dedup-before-after.md): exact-ID tăng nhưng số câu đủ căn cứ chính không tăng.
