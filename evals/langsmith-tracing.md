# Level 2 — Logging Traces với LangSmith

**Goal:** từ một câu trả lời trên UI, xem được câu hỏi, lịch sử, nguồn thực sự đã truy xuất và kết quả sinh để xác định bước gây lỗi.

## Bật và thực hành

1. Trong LangSmith, tạo API key tại Settings → API Keys. Điền vào `LANGSMITH_API_KEY` trong `.env` ở máy của bạn. Không dùng khóa OpenAI cho dòng này.
2. Đã đặt `LANGSMITH_TRACING=true` và `LANGSMITH_PROJECT=rag-traffic-vn`. Endpoint mặc định là US `https://api.smith.langchain.com`; nếu workspace thuộc vùng khác, dùng endpoint tương ứng của workspace. `LANGSMITH_WORKSPACE_ID` chỉ cần khi khóa của bạn yêu cầu chỉ định workspace.
3. Khởi động lại API bằng `make serve` (dừng tiến trình cũ trước nếu đang giữ cổng 8000).
4. Mở UI ở `http://127.0.0.1:8000`, hỏi một câu tự nhiên rồi hỏi tiếp trong cùng phiên.
5. Mở project `rag-traffic-vn` trong LangSmith, tìm `rag-traffic-chat`. Mở từng bước con và đối chiếu nguồn với câu trả lời. Các lượt cùng `session_id` được nhóm thành thread.

Khi bật, nội dung câu hỏi, lịch sử, nguồn và câu trả lời được gửi tới project LangSmith đã cấu hình. Trường credentials không được đưa vào inputs/metadata. Đặt `LANGSMITH_TRACING=false` rồi khởi động lại nếu muốn tắt.

## Đọc trace

- `rag-traffic-chat`: câu hỏi, lịch sử của phiên trước lượt hiện tại; đầu ra là câu trả lời, mode và nguồn.
- `retrieve-sources`: query, top_k, min_score; đầu ra gồm chunk ID, văn bản/điều, nội dung, score và rank. Query retrieval hiện chưa được viết lại dựa vào lịch sử.
- `generate-answer`: system prompt, query, tối đa ba lượt lịch sử được dùng, nguồn và model; đầu ra gồm answer và mode. Đây là bước xử lý có cả fallback, nên được ghi là chain, không giả định luôn có lời gọi LLM.
- Metadata: `session_id`, model, cấu hình retrieval, index manifest và hash code. SDK ghi thời gian bắt đầu/kết thúc cho từng bước.

Chưa ghi token usage/chi phí hoặc raw HTTP response. Nếu generation chuyển về `evidence_only`, xem mode và thông báo trong câu trả lời; không coi mọi lượt hoàn thành là câu trả lời RAG thành công. Lỗi retrieval được ghi và tiếp tục trả lỗi cho API.

`/search` trả thêm `trace_id` để đối chiếu lượt xử lý. ID được tạo không có nghĩa upload đã thành công. `/health` có `tracing_status`: `disabled`, `missing_api_key`, `configured`, `initialization_error`, hoặc `upload_error`. `configured` chỉ xác nhận có cấu hình/client; phải thấy trace trên LangSmith mới xác nhận kết nối thực tế. Lỗi upload không làm gọi lại model. Dữ liệu được SDK gửi theo lô và flush khi server dừng bình thường; dừng cưỡng bức có thể mất trace đang chờ.

Cập nhật: Shiny hiện đọc trực tiếp trace LangSmith và ghi answer_pass/review_reason về cùng trace, đồng thời vẫn hỗ trợ run JSONL cục bộ. Xem `review/README.md`. Các eval runners cũng chưa gửi trace LangSmith; tích hợp hiện tập trung `/search` của UI/API. `make check` tắt tracing thật và dùng client giả lập cho test tích hợp.

## Trạng thái kiểm chứng

Đã kiểm tra bằng SDK thật với transport được giả lập: cấu trúc cha–con, lịch sử giữa hai lượt API, nội dung nguồn, không serialize credentials, tắt/thiếu khóa, lỗi retrieval và lỗi upload. Toàn bộ 34 test pass. Ngày 2026-09-08 đã gọi `/search` thật và đọc lại trace từ LangSmith API: root và hai bước con đều hoàn tất, không báo lỗi; mode `rag`. Đã xác nhận upload cloud, chưa kiểm tra giao diện bằng trình duyệt.

**Bài thực hành cần hoàn thành:** tự mở một trace và chỉ ra đoạn nào model đã thấy để đưa ra một kết luận. Có logging là điều kiện để quan sát; đọc được bằng chứng mới đạt goal học.

Tài liệu chính thức: [Custom instrumentation](https://docs.langchain.com/langsmith/annotate-code), [cấu hình client](https://docs.langchain.com/langsmith/trace-without-env-vars), [threads](https://docs.langchain.com/langsmith/threads).

Trace kiểm chứng đầu tiên: `01a07d06-517e-7633-9a21-17eddabcd128`. [Mở trong LangSmith](https://smith.langchain.com/o/2d8c44c4-6d13-4f24-83e2-dd189e50fc41/projects/p/1a9b8ad6-f915-429f-a9b0-a311549a0e86/r/01a07d06-517e-7633-9a21-17eddabcd128?poll=true).

## Kiểm chứng bằng API SmithDB mới

Lần xác minh đầu tiên dùng lệnh tạm `read_run` và `get_run_url`, gây cảnh báo legacy. Hai lệnh này không nằm trong luồng chat. Đã thay cách kiểm chứng bằng module dùng `await client.runs.retrieve(...)` và `await client.runs.get_url(...)`, truyền project_id và selects rõ ràng:

```bash
.venv/bin/python -m evals.verify_langsmith \
  --project-id 1a9b8ad6-f915-429f-a9b0-a311549a0e86 \
  --run-id 01a07d06-517e-7633-9a21-17eddabcd128
```

Đã chạy trên cloud ngày 2026-09-08: đọc được trace trạng thái success và URL qua API mới, không phát sinh deprecation warning từ SDK. Lệnh chỉ đọc trace, không gọi GPT. Cảnh báo lịch sử trên dashboard không được xóa bởi việc chạy API mới.
