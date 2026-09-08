# RAG Traffic VN

Baseline RAG có thể tái lập để tra cứu văn bản pháp luật giao thông Việt Nam. Hệ thống trích xuất PDF/DOC/DOCX, chia theo điều, tạo embedding bằng `intfloat/multilingual-e5-small`, tìm cosine bằng FAISS và trả nguồn theo từng đoạn.

> Dữ liệu hiện được phục hồi từ bản lưu tháng 3/2025. Chưa có kiểm kê đầy đủ tình trạng hiệu lực, văn bản sửa đổi hoặc bãi bỏ. Kết quả chỉ dùng để tra cứu và phải được đối chiếu với nguồn pháp luật chính thức.

Kiểm tra nội bộ hiện không tìm thấy `168/2024/NĐ-CP` hoặc `36/2024/QH15` trong corpus. Đây là khoảng trống dữ liệu đã biết, không phải lỗi retrieval.

## Những gì đã thay đổi so với prototype

- Dữ liệu nguồn, index sinh ra và archive được tách khỏi mã nguồn, đồng thời bị Git bỏ qua.
- Mỗi chunk có ID và SHA-256 duy nhất; bản trùng chính xác được loại khi ingest.
- File có tên “Dự thảo” bị loại khỏi index mặc định và được ghi vào báo cáo ingestion.
- FAISS dùng cosine đúng cách: embedding được chuẩn hóa rồi tìm bằng `IndexFlatIP`.
- `manifest.json` lưu model, chiều vector, số chunk và hash metadata. API từ chối nạp index bị lệch.
- API vẫn khởi động và báo `/health` rõ ràng nếu chưa tạo index.
- Lịch sử được tách theo `session_id`, có giới hạn bộ nhớ thay vì dùng một biến toàn cục cho mọi người.
- Không có API key trong code. Khi chưa cấu hình LLM, hệ thống chạy ở chế độ `evidence_only`.
- Frontend hiển thị nguồn có cấu trúc và không render HTML do LLM sinh ra.

## Cấu trúc

```text
rag_traffic/                 # ingestion, indexing, retrieval và generation
tests/                       # unit tests offline
static/index.html            # giao diện
data/raw/Thongtu/            # dữ liệu đã giải nén (không commit)
data/index/                  # chunks + FAISS + manifest (có thể tái tạo)
data/legacy/                 # metadata/index cũ để đối chiếu
data/archives/               # ZIP gốc; có chứa secret lịch sử, không commit
metadata.py                  # CLI ingestion
embeddings.py                # CLI tạo index
retrieval.py                 # CLI tìm kiếm
app.py                       # FastAPI
```

## Cài đặt

Khuyến nghị `uv` và PyTorch CPU để tránh tải các gói CUDA không cần thiết:

```bash
make install
```

Hoặc thực hiện thủ công:

```bash
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python torch \
  --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt
```

Để OCR PDF scan trên Ubuntu/Debian:

```bash
sudo apt-get install poppler-utils tesseract-ocr tesseract-ocr-vie
```

Nếu chưa có Tesseract, ingestion vẫn hoàn tất các tài liệu đọc được và ghi danh sách lỗi vào `data/index/ingestion-report.json`.

Khi không có quyền `sudo`, pipeline cũng tự nhận bản cài user-local tại `~/.local/opt/tesseract`. Có thể đổi vị trí bằng `RAG_TESSERACT_ROOT` hoặc trỏ thẳng binary qua `RAG_TESSERACT_CMD`.

## Tạo dữ liệu và index

```bash
make ingest
make index
```

Các file được sinh:

```text
data/index/chunks.jsonl
data/index/ingestion-report.json
data/index/faiss.index
data/index/manifest.json
```

[Model card E5](https://huggingface.co/intfloat/multilingual-e5-small) yêu cầu prefix `passage:` và `query:` cho tác vụ retrieval, kể cả với ngôn ngữ không phải tiếng Anh. Pipeline tự thêm đúng hai prefix này. FAISS dùng `IndexFlatIP` trên vector đã chuẩn hóa để inner product tương đương cosine, theo [tài liệu FAISS](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes).

## Chạy

Tìm thử trên CLI:

```bash
.venv/bin/python retrieval.py "Quy định về tốc độ tối đa của xe máy?"
```

Chạy web/API:

```bash
make serve
```

Mở `http://127.0.0.1:8000`. Kiểm tra trạng thái tại `GET /health` và OpenAPI tại `/docs`.

### Bật phần sinh câu trả lời

Tạo `.env` từ `.env.example` nếu chưa có, rồi điền OpenAI API key:

```dotenv
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-5.4-mini
```

Ứng dụng gọi trực tiếp OpenAI Chat Completions API. Model mặc định là `gpt-5.4-mini`, có thể đổi qua `OPENAI_MODEL`. Khi chưa có `OPENAI_API_KEY`, endpoint `/search` vẫn hoạt động nhưng chỉ trả các đoạn bằng chứng. Khởi động lại server sau khi sửa `.env`.

## Kiểm thử

```bash
make test
```

Unit tests không cần gọi LLM. Trước khi dùng thực tế cần bổ sung một bộ câu hỏi–đáp án chuẩn có điều khoản làm căn cứ, rồi đo ít nhất Recall@k, MRR và độ chính xác trích dẫn.

## An toàn dữ liệu

- Không commit `data/`, ZIP hoặc `.env` lên repository công khai.
- Archive `src-*.zip` được phục hồi có chứa một OpenRouter key lịch sử. Key đó phải được thu hồi và không được giải nén source code vào repository.
- Kho hiện có cả dự thảo và nhiều bản PDF/DOCX của cùng văn bản. Chưa được phép suy luận hiệu lực chỉ từ ngày hoặc tên file.

## Review traces in Shiny

```bash
make review-install
make review
```

Open `http://127.0.0.1:8001`. The English interface loads the configured LangSmith project, shows conversation history and retrieved sources, and writes `answer_pass` / `review_reason` to the original trace. Corrected answers are optional. Use **Save & next** for the normal review flow. Reviewing does not call GPT.

Local eval batches and existing SQLite labels are still available from **Data source**. See [review/README.md](review/README.md) for refresh, filtering, export and save behavior.

## Kiểm tra sau mỗi thay đổi

Chạy `make check` để chạy test và lưu kết quả gắn với hash code/tests trong `evals/runs/<UTC>-tests/`. Khi sửa retrieval, chạy thêm `make eval-retrieval` để đo bộ 10 câu với embedding đã cache. Hai lệnh không gọi GPT. Xem [nhịp thực hành và cách đọc báo cáo](evals/regular-checks.md).

## LangSmith tracing cho UI/API

Điền `LANGSMITH_API_KEY` trong `.env`, bật `LANGSMITH_TRACING=true`, rồi khởi động lại `make serve`. Mỗi lượt `/search` ghi trace `rag-traffic-chat` với hai bước retrieval/generation trong project `rag-traffic-vn`. Câu hỏi, lịch sử, nguồn và câu trả lời được gửi tới project này. Không cần LangChain.

Xem [cách cấu hình và đọc trace](evals/langsmith-tracing.md). `/health` báo trạng thái cấu hình; chỉ khi thấy trace trên LangSmith mới xác nhận upload thành công. Shiny hiện đọc trực tiếp trace LangSmith và lưu feedback về đúng trace; vẫn hỗ trợ run cục bộ.

## Judge pilot and blind review

`make judge` explicitly runs a paid, bounded judge pilot on 10 existing traces without regenerating answers. Completed batches appear in Shiny as **Blind review** sources. Judge results and first human labels stay separate from LangSmith review feedback. See [evals/judge-guide.md](evals/judge-guide.md); the current pilot is not yet calibrated against independent human labels.
