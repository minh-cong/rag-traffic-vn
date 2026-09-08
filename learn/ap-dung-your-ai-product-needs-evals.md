# Áp dụng toàn bộ “Your AI Product Needs Evals” vào một dự án RAG: từ test đầu tiên đến hệ thống cải tiến có bằng chứng

Một chatbot trả lời trôi chảy chưa cho biết nó đáng tin. Một thư mục chứa hàng chục test cũng chưa chứng minh câu trả lời đúng. Điều cần xây là một vòng phản hồi: nhìn thấy hành vi, xác định vấn đề, sửa có mục đích và kiểm tra xem thay đổi có thực sự giúp người dùng hay không.

Bài này đi theo thứ tự của [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/index.html) của Hamel Husain và áp dụng từng ý vào **RAG Traffic VN**, một repo tra cứu tài liệu giao thông Việt Nam. Đây là bài thực hành và thiết kế hệ thống, không phải bản dịch bài gốc. Các lựa chọn kỹ thuật cụ thể thuộc dự án này, không phải yêu cầu bắt buộc của Hamel.

Mỗi phần trả lời ba câu: mục tiêu là gì, thực hiện trong repo thế nào, và bằng chứng nào cho thấy đã đạt mục tiêu. Những gì đã chạy được phân biệt với những gì mới là thiết kế để triển khai tiếp. Ngày ghi nhận: 08/09/2026.

Các con số pháp luật bên dưới chỉ là đối tượng kiểm thử theo corpus lịch sử. Bài không xác nhận chúng là quy định đang có hiệu lực để áp dụng ngoài đời.

## 1. Motivation: cần eval để quyết định nên sửa gì

**Goal: giảm sự mơ hồ khi quyết định thay đổi hệ thống.**

Trong case Lucy của Hamel, trợ lý làm việc với dữ liệu bất động sản và CRM. Một yêu cầu có thể đi qua nhiều bước, và câu trả lời cuối cùng sai không tự chỉ ra bước gây lỗi. RAG Traffic VN gặp cùng vấn đề: câu trả lời sai có thể bắt đầu từ tài liệu bị trích xuất hỏng, chunk thiếu đoạn, retrieval lấy nhầm nguồn, hoặc model diễn giải vượt quá căn cứ.

Luồng hiện tại của repo là:

```text
PDF/DOCX → trích xuất và chia đoạn → embedding → FAISS
                                                  ↓
Câu hỏi → tìm nguồn → ghép nguồn và lịch sử → GPT → câu trả lời
```

Nếu gặp lỗi rồi lập tức sửa prompt, ta đang đặt cược rằng generation là nguyên nhân. Eval giúp kiểm tra giả thuyết đó trước.

Ví dụ thật: bộ ca ban đầu có một câu hỏi về đối tượng được cấp IDP. Câu trả lời thiếu điều kiện giấy phép PET. Xem retrieval mới biết Điều 6 cần thiết không nằm trong top-k. Model không được đưa căn cứ cần dùng. Yêu cầu nó “trả lời chính xác hơn” chưa giải quyết được vấn đề truy xuất.

Dấu hiệu đã đạt goal không phải “đã cài LangSmith”, mà là trả lời được: *ca này hỏng ở đâu, bằng chứng nào cho thấy điều đó, và thay đổi nào có khả năng tác động đúng nguyên nhân?*

## 2. Iterating Quickly: đánh giá, debug và thay đổi phải nối với nhau

**Goal: rút ngắn thời gian từ phát hiện lỗi đến biết một cách sửa có hiệu quả.**

Vòng lặp áp dụng trong repo:

1. Chạy câu hỏi hoặc test để quan sát lỗi.
2. Đọc dữ liệu trung gian để xác định nguyên nhân.
3. Thay một hành vi cụ thể.
4. Chạy lại ca lỗi và các ca bảo vệ hành vi cũ.
5. So sánh bằng chứng trước/sau rồi quyết định giữ thay đổi.

Ta đã thực hiện một vòng như vậy với loại trùng kết quả retrieval. Code cũ coi hai chunk cùng văn bản, cùng điều là trùng. Nhưng một điều có thể chứa đoạn A về đường khô và đoạn B về trời mưa. Bỏ B làm mất căn cứ dù nó khác A.

Ta tạo test với ứng viên và score cố định để tái hiện lỗi, sửa khóa loại trùng, rồi chạy lại cả test logic và bộ câu hỏi thật. Cách làm này minh họa rõ hơn việc liên tục sửa prompt rồi đọc một câu trả lời mới để tự đánh giá.

## 3. The Types of Evaluation: ba cấp trả lời ba câu hỏi khác nhau

**Goal: chọn phép đo phù hợp với điều đang muốn biết.**

| Cấp | Câu hỏi cần trả lời | Áp dụng vào repo |
|---|---|---|
| Level 1: tests/assertions | Hành vi có vi phạm quy tắc kiểm tra được bằng code không? | Số nguồn, lọc score, loại trùng, toàn vẹn chunk, xử lý lỗi |
| Level 2: human/model eval | Câu trả lời có đúng, đủ điều kiện và có căn cứ không? | Đọc trace, chấm toàn bộ câu trả lời, ghi lý do |
| Level 3: A/B testing | Thay đổi có cải thiện kết quả sử dụng thực tế không? | So sánh hai phiên bản trên người dùng và tác vụ thật |

Ba cấp bổ sung cho nhau. Pass Level 1 không thay thế Level 2. Một bộ offline đạt điểm cao không tự chứng minh người dùng hoàn thành công việc tốt hơn.

Ta chọn học theo thứ tự bài gốc. Điều đó không có nghĩa quá trình làm sản phẩm phải tuyến tính: lỗi từ Level 2 thường quay lại bổ sung test Level 1.

## 4. Level 1, Step 1: Write Scoped Tests

**Goal: biến yêu cầu mơ hồ thành hành vi có thể xác minh.**

Không bắt đầu bằng “RAG phải tốt”. Bắt đầu bằng một tính năng: lựa chọn các đoạn nguồn sau khi tìm kiếm vector.

| Tình huống | Kỳ vọng đã thống nhất |
|---|---|
| k=6 nhưng chỉ hai ứng viên đạt ngưỡng | Trả hai, không bù nguồn kém để đủ sáu |
| Không ứng viên nào đạt ngưỡng | Trả danh sách rỗng |
| Hai đoạn khác nội dung, cùng điều | Giữ cả hai nếu đủ điều kiện và còn chỗ trong k |
| Hai bản cùng văn bản chỉ khác khoảng trắng | Giữ một bản |
| Cùng chữ nhưng thuộc hai văn bản khác nhau | Không tự gộp thành một căn cứ |

Ngoài kỳ vọng riêng cho từng ca, dùng assertion chung: rank liên tục từ 1, ID phải thuộc tập chunk đầu vào, nội dung và metadata phải khớp dữ liệu gốc.

Điểm cần hiểu: `k` là giới hạn số kết quả, không phải lời hứa có từng ấy nguồn phù hợp. Tương tự, trả rỗng chỉ nói không tìm thấy ứng viên qua bộ lọc hiện tại; nó không chứng minh toàn bộ corpus không có câu trả lời.

Các test này nằm trong `tests/test_retriever.py`. Assertion nên có thể tái sử dụng khi phù hợp, chẳng hạn kiểm tra toàn vẹn dữ liệu hoặc xác nhận kết quả trước khi trả về. Repo mới dùng chúng trong test; chưa nối chúng thành cơ chế tự động retry khi inference. Nếu thêm retry, phải giới hạn số lần và chỉ retry lỗi có khả năng sửa được, tránh lặp một thao tác không thay đổi gì.

## 5. Level 1, Step 2: Create Test Cases

**Goal: chủ động tạo dữ liệu khiến các tình huống cần kiểm tra thực sự xảy ra.**

Có hai nhóm dữ liệu khác nhau.

**Dữ liệu kiểm soát** cố định score và ứng viên, thay encoder/FAISS bằng đối tượng giả, nhưng giữ hàm lựa chọn kết quả thật. Nó giúp biết chắc một ca thất bại là do logic cần kiểm tra, không phải biến động semantic search.

**Câu hỏi trên corpus thật** chạy embedding và retrieval thực tế. Bộ `evals/corpus-seed-10.jsonl` được đề xuất từ tài liệu có trong repo, kèm nguồn kỳ vọng. Nó là bộ khởi đầu để quan sát, không phải ground truth hoàn chỉnh đã được chuyên gia duyệt.

Ban đầu câu hỏi có dạng “Theo bảng tại Điều 7 của Thông tư… trong corpus”. Cách này thuận lợi khi kiểm tra có kiểm soát, nhưng tiết lộ vị trí nguồn cho retriever. Người dùng thật thường không biết tên điều luật.

Một bước mở rộng là hỏi tự nhiên:

> Tôi đi xe mô tô ngoài khu dân cư, trên đường có dải phân cách giữa, không phải cao tốc và không có biển hạn chế tốc độ riêng. Mức tối đa là 60 hay 70 km/h?

Câu này không chỉ cần tìm bảng tốc độ. Hệ thống còn phải nối mô tả “dải phân cách giữa” với khái niệm đường đôi. Như vậy việc đổi cách hỏi làm lộ một năng lực mà bộ seed dễ chưa đo được.

Khi tạo dữ liệu tổng hợp, cần kiểm tra cả tính tự nhiên và căn cứ. Model có thể tạo câu hỏi nghe hợp lý nhưng corpus không đủ thông tin; cũng có thể vô tình ghi đáp án vào câu hỏi. Không lấy số lượng câu làm thước đo chất lượng bộ test.

Không nhất thiết mọi eval hành vi LLM đều đạt 100% mới được dùng; mức chấp nhận là quyết định sản phẩm, như Hamel thảo luận. Nhưng không vì vậy mà chấp nhận một bug logic xác định, chẳng hạn bỏ mất đoạn B trái với đặc tả đã chốt.

## 6. Level 1, Step 3: Run & Track Your Tests Regularly

**Goal: biết kết quả thuộc phiên bản nào và có bị thoái lui sau thay đổi không.**

Repo có hai lệnh thực hành:

```bash
make check
make eval-retrieval
```

`make check` chạy suite tự động và lưu `pytest.txt`, `junit.xml`, `tests.json`. Manifest có commit, trạng thái Git, hash các file source/tests, Python và packages. Lượt gần nhất khi tích hợp LangSmith có 34 test pass.

Chỉ lưu commit chưa đủ vì repo có code chưa commit. Hash source cho phép phân biệt hai trạng thái làm việc trên cùng commit. Tuy nhiên, hash không phục hồi được code: muốn tái tạo đầy đủ vẫn cần quản lý và lưu phiên bản source.

`make eval-retrieval` đo 10 câu bằng embedding thật, không gọi GPT. Báo cáo lưu nguồn, score/rank, cấu hình k/ngưỡng, dataset/corpus hash, index manifest và metadata code ở các lượt mới.

Nhịp sử dụng: chạy test trước/sau thay đổi; thêm retrieval benchmark khi sửa thành phần truy xuất; khi sửa generation phải có lượt sinh và chấm câu trả lời riêng. Chưa đặt lịch CI hoặc dashboard theo thời gian. CI là lựa chọn triển khai, không phải điều kiện để bắt đầu học đúng tinh thần bài.

### Bài học từ một metric tăng

Sau sửa loại trùng, với cùng k=6 và ngưỡng 0,55:

| Kết quả | Trước | Sau |
|---|---:|---:|
| Câu tìm đủ ID gold | 6/10 | 8/10 |
| Recall gold trung bình theo câu | 0,65 | 0,80 |
| Đủ căn cứ chính theo đối chiếu của trợ lý | 9/10 | 9/10 |

Hai ca tăng điểm vì lấy thêm bản DOCX đúng ID gold, trong khi bản PDF tương đương đã có từ trước. Điểm exact-ID tăng nhưng chưa tìm thêm kiến thức cần cho câu trả lời.

Ta giữ sửa lỗi vì test chứng minh nó bảo vệ đúng hành vi đoạn bổ sung. Ta không tuyên bố chất lượng RAG tăng chỉ từ metric này. Bài học có thể mang sang dự án khác: hiểu phép đo đang đếm cái gì trước khi dùng nó quyết định sản phẩm.

## 7. Level 2: Logging Traces

**Goal: có đủ thông tin để giải thích một câu trả lời bằng các bước tạo ra nó.**

Repo dùng SDK LangSmith trực tiếp, không cần chuyển pipeline sang LangChain. Mỗi yêu cầu `/search` tạo cấu trúc:

```text
rag-traffic-chat
├── retrieve-sources
└── generate-answer
```

Root lưu câu hỏi, lịch sử, câu trả lời và nguồn. Bước retrieval lưu query, k/ngưỡng, chunk ID, nội dung, rank, score. Bước generation lưu system prompt, lịch sử được dùng, nguồn và model; outputs có answer/mode. Metadata có session_id, index manifest và hash code. Thời gian từng bước do SDK ghi.

Generation span là chain vì có cả nhánh fallback không gọi model. `mode=rag` chỉ nói đã dùng nhánh sinh câu trả lời; nó không phải nhãn Đạt. Token usage và chi phí thực tế chưa được ghi trong tích hợp này.

Đã xác minh trace thật xuất hiện trên LangSmith bằng API đọc lại, không chỉ dựa vào việc có `trace_id`. Cấu hình nằm trong `.env`; credentials không được serialize vào input. Khi bật, nội dung hội thoại và nguồn được gửi lên project đã cấu hình. Upload lỗi không làm gọi lại GPT.

### Trace không phải memory

API giữ tối đa sáu lượt hỏi–đáp mỗi phiên trong RAM, generation dùng ba lượt gần nhất. Restart server làm mất lịch sử. Retrieval hiện tìm theo câu mới, chưa rewrite query từ history.

Vì vậy, nhìn thấy lịch sử trong trace chỉ xác nhận generation có ngữ cảnh hội thoại. Nó không chứng minh retriever hiểu các tham chiếu như “bằng đó”, và LangSmith không tự biến thành bộ nhớ cho chatbot.

### Một lỗi tích hợp cũng thành bài học

Lần xác minh đầu dùng `read_run` và `get_run_url`, gây cảnh báo deprecated. Cách kiểm chứng đã đổi sang `await client.runs.retrieve` và `await client.runs.get_url`, có project ID và field selection. Với feedback mới, dùng khóa tra cứu gồm run ID, project UUID qua `session_id`, và start_time theo migration. Cần phân biệt `session_id` của API feedback này với session_id hội thoại trong metadata.

Tích hợp chạy được hôm nay chưa có nghĩa mọi API nó dùng đều thích hợp để duy trì lâu dài. Cảnh báo runtime là dữ liệu để bảo trì, không nên bỏ qua.

## 8. Looking At Your Traces: xem nhanh và chấm nhất quán

**Goal: giảm công tìm bằng chứng để người chấm tập trung vào quyết định.**

Shiny đã được xây để đặt câu hỏi/câu trả lời, nguồn và phần đánh giá lên cùng màn hình. Nó đọc run JSONL cục bộ và lưu nhãn SQLite. LangSmith hiện nhận trace từ UI/API và cũng có feedback.

Hai công cụ overlap. Chấm cùng một trace ở hai nơi mà chưa đồng bộ sẽ tăng công và làm khó xác định nhãn nào là nguồn chính. Cập nhật sau lượt thực hành: Shiny đã được nối trực tiếp với LangSmith, giao diện tiếng Anh. Reviewer đọc trace UI/API và lưu answer_pass/review_reason về đúng trace trên cloud; run eval cục bộ vẫn có chế độ riêng. Người dùng không cần chấm lại cùng trace ở cả hai giao diện.

Tự làm viewer có ý nghĩa khi nó giải quyết một trở ngại cụ thể, như cần so nguồn chuẩn với nguồn retrieved mà giao diện hiện tại khiến thao tác quá nhiều. Hamel ưu tiên khả năng xem dữ liệu thuận tiện; không phải dự án nào cũng cần cả LangSmith lẫn Shiny.

### Rubric nhị phân của dự án

`evals/rubric.md` quy định Đạt khi câu trả lời đúng yêu cầu, có căn cứ, giữ điều kiện quan trọng và biết giới hạn. Chấm toàn bộ câu trả lời, không chỉ ý chính. Không chấm Trượt vì văn phong chưa đẹp. Chưa đủ cơ sở chấm thì để chưa chấm, không dùng một nhãn chất lượng thứ ba thay cho việc bỏ qua.

Trên LangSmith:

- `answer_pass`: categorical, Đạt=1, Trượt=0.
- `review_reason`: freeform, nêu nhận định có vấn đề và nguồn đối chiếu.

Theo lựa chọn của người dùng, trợ lý cũng ghi vào hai trường này. Metadata/comment ghi người chấm là trợ lý. Khi phân tích sau này, phải dùng provenance để phân biệt người và máy; tên trường giống nhau không biến nhãn trợ lý thành nhãn chuyên gia.

### Hai quan sát ban đầu

Một câu hỏi về IDP Việt Nam được trả lời đúng ý chính, nhưng thêm “bằng lái còn hiệu lực” rồi dẫn hai nguồn không trực tiếp nêu điều kiện đó. Một ca tiếp theo phân biệt IDP Việt Nam và IDP nước ngoài đúng, nhưng phần bổ sung bỏ điều kiện hạng xe trong nguồn.

Theo rubric nghiêm về toàn bộ câu trả lời và nguồn trích dẫn, trợ lý đã chấm Trượt. Đây là quyết định theo rubric, không phải phán quyết rằng mọi nhận định pháp luật đó đều sai. Những ca ranh giới như “điều kiện có được suy ra từ lịch sử hay cần nguồn trực tiếp?” rất phù hợp để con người thảo luận và hiệu chỉnh rubric. Không dùng chúng làm gold bất khả tranh luận.

### Lượt đọc thêm năm câu tự nhiên

Năm lượt API thật được chạy; ca trời mưa tiếp nối ca đường khô trong cùng phiên, các ca khác độc lập. Trợ lý đọc câu trả lời và nguồn rồi ghi feedback, không dùng một LLM judge độc lập đã hiệu chuẩn.

| Ca | Kết quả theo rubric v1 | Bằng chứng chính |
|---|---|---|
| Đúng 80 km/h, đường khô, cách 50 m đủ chưa? | Đạt | Nguồn có mốc 55 m; model áp dụng đúng biên 80 |
| Trời mưa, giữ 55 m hay cứ nhân đôi? | Đạt | Giữ điều kiện “thích hợp lớn hơn”; không bịa công thức |
| Xe gắn máy điện đường thường chạy 50 km/h | Đạt | Đối chiếu đúng giới hạn 40 trong nguồn; không tự cho phép vào cao tốc |
| Mô tô, có dải phân cách, chọn 60 hay 70 | Trượt | Phần thêm về chấp hành biển dẫn điều nói về đặt biển, chưa hỗ trợ trực tiếp; retrieval thiếu định nghĩa đường đôi |
| Người nước ngoài có tạm trú và bằng PET còn hạn xin IDP | Đạt | Giữ phân biệt tạm trú/thường trú và không nhầm cấp IDP với đổi GPLX |

Kết quả 4/5 chỉ mô tả nhóm nhỏ này. Không suy ra chatbot chính xác 80% ngoài đời. Câu hỏi do trợ lý đề xuất và trợ lý cũng chấm, nên chưa độc lập; còn có rủi ro chung về cách chọn ca và diễn giải rubric.

Điểm đáng điều tra là câu mô tô cần nhiều căn cứ: định nghĩa đường và bảng tốc độ. Còn pattern câu trả lời thêm ý rồi dẫn nguồn chưa đủ đã xuất hiện thêm một lần. Hai việc này cần thí nghiệm riêng, không gộp thành một lần sửa lớn.

### Cần đọc bao nhiêu?

Hamel khuyên lúc đầu đọc nhiều, gồm test cases và trace người dùng. Repo hiện ít dữ liệu nên đọc toàn bộ nhóm mới là khả thi. Khi tăng quy mô, có thể lấy mẫu theo chủ đề, kiểu lỗi, nhiều lượt hội thoại, nguồn thiếu hoặc phản hồi tiêu cực; vẫn cần một phần mẫu ngẫu nhiên để không chỉ nhìn các ca đã biết là xấu.

Một bảng thống kê nhãn chỉ hữu ích khi có mẫu số và cách lấy mẫu. Nhãn máy không được tính thành bằng chứng con người đồng thuận nếu chưa có lượt chấm độc lập.

## 9. Automated Evaluation with LLMs: thiết kế judge và eval cho chính judge

**Goal: mở rộng số trace được xem mà vẫn biết mức tin cậy của người chấm tự động.**

Cập nhật: repo đã có judge riêng dùng GPT-5.4 mini, chạy pilot 10 trace và lưu snapshot prompt/rubric/input cùng kết quả. Shiny có Blind review để lưu quyết định đầu tiên của người chấm trước khi reveal judge. Chưa có nhãn người độc lập nên chưa đo được độ bám người chấm; các lần trợ lý chấm trước đây không trở thành human gold. Xem `evals/judge-guide.md`.

Thiết kế đầu vào của judge cho dự án:

```text
query + history thực tế
answer cần chấm
retrieved sources đầy đủ
rubric có phiên bản
```

Nếu đo chất lượng retrieval, thêm gold evidence đã được kiểm tra riêng. Nếu chỉ đưa retrieved sources, judge không thể biết chắc corpus có nguồn khác bị bỏ sót. Phải tách hai nhiệm vụ này.

Đầu ra nên có verdict, lý do, nhận định bị đánh dấu và source ID đối chiếu. Dữ liệu câu trả lời/nguồn là đối tượng để chấm, không được coi là chỉ thị thay đổi rubric. Thiếu căn cứ để quyết định thì chuyển sang hàng cần người xem, thay vì bịa một nhãn tự tin.

Quy trình hiệu chuẩn đề xuất:

1. Tạo tập ca có pass/fail và các ca ranh giới; con người chấm độc lập trước khi xem nhãn máy.
2. Nhờ người hiểu domain phân xử các vấn đề luật; người chưa có domain có thể kiểm tra citation và logic, nhưng không tự xác nhận hiệu lực hoặc ngoại lệ ngoài tài liệu.
3. Giữ riêng nhãn human và model bằng nguồn gốc/phiên bản; không dùng nhãn do trợ lý tạo làm nhãn human tham chiếu.
4. Chỉnh prompt judge trên tập phát triển. Chia tách theo hội thoại và họ tình huống để các paraphrase gần giống không rơi cả train/dev lẫn test.
5. Đo trên tập giữ lại, kiểm tra bất đồng và tiếp tục lấy mẫu định kỳ sau khi dùng.

Đặt “Trượt” là lớp dương:

```text
Precision lỗi = số ca người và judge cùng chấm Trượt / số ca judge chấm Trượt
Recall lỗi    = số ca người và judge cùng chấm Trượt / số ca người chấm Trượt
```

Precision thấp nghĩa là gây nhiều báo động giả; recall thấp nghĩa là bỏ lọt lỗi. Khi mẫu số bằng không phải báo không xác định, không tự ghi 100%. Agreement tổng có thể gây hiểu nhầm nếu hầu hết câu đều Đạt.

Ví dụ giả định: 95/100 ca Đạt; judge luôn chấm Đạt sẽ có agreement 95% nhưng không bắt được lỗi nào. Đây là ví dụ giải thích metric, không phải kết quả đo ở repo.

Hamel gợi ý dùng model đủ mạnh cho việc phê bình và ưu tiên chỉnh prompt để căn chỉnh judge. Chọn model tốn hơn có thể hợp lý nếu tiết kiệm thời gian review, nhưng phải đo chi phí trên workload thật. Bài này chưa đưa ra kết quả chọn model hay giá chi phí.

**Điều kiện hoàn thành:** có nhãn human độc lập, confusion matrix trên tập giữ lại, phiên bản judge và quyết định về lỗi nào có thể chấp nhận. Chỉ viết được prompt chấm chưa đủ.

## 10. Level 3: A/B Testing

**Goal: kiểm tra thay đổi có cải thiện kết quả sử dụng thật, không chỉ điểm offline.**

Chưa có người dùng đủ để thực hiện A/B test đáng tin ở repo. Chạy hai prompt trên cùng bộ năm câu là so sánh offline, không phải A/B về tác động sản phẩm.

Thiết kế áp dụng khi sẵn sàng:

- A là phiên bản đã có mốc đo; B thay một thành phần có giả thuyết rõ, chẳng hạn query rewrite hoặc prompt giữ điều kiện.
- Phân nhóm ổn định theo người dùng hoặc hội thoại. Không đổi biến thể giữa các lượt trong cùng phiên.
- Xác định trước tác vụ thành công là gì: người dùng tìm được căn cứ phù hợp và hoàn thành câu hỏi tra cứu, được kiểm chứng bằng cách phù hợp với tác vụ.
- Theo dõi thêm mức lỗi có ảnh hưởng, độ trễ, chi phí, tỷ lệ phải hỏi lại và bỏ dở. Click nguồn là tín hiệu phụ; nhiều click cũng có thể do khó hiểu.
- Xác định lượng dữ liệu và thời gian dựa vào baseline, độ biến động và mức thay đổi có ý nghĩa; không tự chọn một số nhỏ rồi kết luận thắng.

Không đưa thay đổi có lỗi đã biết nghiêm trọng cho người dùng chỉ để lấy số liệu. Hamel cho phép hoãn Level 3 đến khi sản phẩm đủ trưởng thành. Ở giai đoạn này, một thiết kế A/B rõ cùng các điều kiện cần có hữu ích hơn một bảng phần trăm được gọi nhầm là thí nghiệm người dùng.

## 11. Evaluating RAG: tách phép đo toàn hệ thống và thành phần

**Goal: biết đang sửa khả năng tìm bằng chứng hay khả năng dùng bằng chứng.**

Bài gốc chỉ nhắc khả năng đánh giá RAG riêng và dẫn tài liệu khác, không trình bày một bộ chỉ số RAG hoàn chỉnh. Phần dưới là cách áp dụng thêm cho repo.

Tách ít nhất ba đối tượng:

| Đối tượng | Bằng chứng cần xem |
|---|---|
| Extraction/chunking | Nội dung có bị cắt mất định nghĩa, bảng có giữ đúng hàng/cột không? |
| Retrieval | Các căn cứ cần thiết có trong top-k, gồm các đoạn bổ sung không? |
| Generation | Từng kết luận và điều kiện có được nguồn hỗ trợ, citation có đúng không? |

Exact-ID recall và MRR hữu ích để theo dõi một tập gold cố định, nhưng không nhận ra bản PDF tương đương DOCX. Nên bổ sung relevance labels hoặc nhóm bằng chứng tương đương đã duyệt, và ghi rõ câu hỏi cần một hay nhiều đoạn để trả lời đủ.

Với ca mô tô, có bảng tốc độ nhưng thiếu định nghĩa đường đôi. Một chỉ số chỉ hỏi “có tìm được bảng không?” sẽ bỏ qua phần thiếu đó. Ngược lại, nếu model nói chưa đủ căn cứ để chốt loại đường, không nên phạt sự thận trọng đúng chỉ để tăng tỷ lệ trả lời trực tiếp.

Thiết kế thí nghiệm tiếp theo là giữ query/config/dataset cố định, thử cách bổ sung định nghĩa liên quan, rồi xem có tìm đủ căn cứ mà không làm mất nguồn ở các ca khác. Chưa triển khai query rewrite, reranker hoặc mở rộng truy xuất trong lượt thực hành này.

## 12. Eval Systems Unlock Superpowers: tái sử dụng dữ liệu đã có

**Goal: một lần thu và review dữ liệu phục vụ nhiều quyết định.**

Một trace có câu hỏi, lịch sử, nguồn, câu trả lời, nhãn và lý do có thể trở thành:

- Ca regression để kiểm tra lần sửa sau.
- Ví dụ hiệu chuẩn judge, nếu nhãn đã đủ tin cậy và chia tập đúng.
- Ví dụ câu trả lời sửa để curate dữ liệu huấn luyện.
- Bằng chứng debug một phản ánh của người dùng.

Đó là giá trị của hạ tầng eval. Tuy nhiên, có dữ liệu không có nghĩa nó tự động đủ chất lượng cho mọi mục đích. Nhãn trợ lý cần review trước khi dùng làm chuẩn human hoặc dữ liệu huấn luyện được tin cậy.

## 13. Fine-Tuning: học hành vi, không thay kho tri thức

**Goal: sửa các pattern hành vi bền vững khi cách đơn giản hơn chưa đủ.**

Theo định hướng của Hamel, fine-tuning phù hợp với cú pháp, phong cách và quy tắc; RAG cung cấp ngữ cảnh và dữ kiện. Trong dự án này, hành vi “giữ điều kiện quan trọng và gắn đúng citation” có thể là mục tiêu huấn luyện. Nhét các con số pháp luật vào trọng số để thay thế cập nhật corpus là một mục tiêu khác và không giải quyết vấn đề hiệu lực tài liệu.

Chưa fine-tune model ở repo. Trước khi làm cần:

1. Chứng minh lỗi lặp lại trên dữ liệu đủ đa dạng.
2. Thử sửa có mục tiêu bằng prompt và/hoặc retrieval, đo trước/sau.
3. Curate các mẫu có input thực tế, nguồn, answer đã sửa và provenance.
4. Chia train/dev/test theo hội thoại/họ ca, loại near-duplicate.
5. So sánh model đã tune với baseline trên tập giữ lại, kể cả ca từng làm đúng, latency và chi phí.

Không chỉ giữ toàn ca lỗi: dữ liệu cần bao phủ các hành vi đúng muốn bảo tồn, ca thiếu căn cứ, nhiều lượt và ranh giới điều kiện. Không tạo answer “chuẩn” bằng cách nhìn gold rồi giả vờ đó là điều model đã được cung cấp. Nếu nguồn retrieval vốn thiếu, phải quyết định sửa nguồn hoặc dạy phản hồi thiếu căn cứ, không dạy đoán đáp án.

### Data Synthesis & Curation

**Goal: tăng độ phủ dữ liệu mà không nhân rộng lỗi.**

Từ ca khoảng cách, có thể tạo các biến thể tốc độ đúng biên, điều kiện đường khô/mưa, có/không biển và câu hỏi nối tiếp. Mỗi biến thể phải được kiểm tra lại vì thay một điều kiện có thể đổi đáp án.

Pipeline đề xuất: sinh câu hỏi → kiểm tra schema và tính toàn vẹn nguồn bằng assertion Level 1 → chạy hệ thống → judge đã hiệu chuẩn hỗ trợ lọc → người xem mẫu và ca khó → lưu answer sửa cùng nguồn và phiên bản.

Đây là tái sử dụng hạ tầng eval, không phải dữ liệu miễn phí tuyệt đối. Phần lao động quan trọng vẫn là curation, chống trùng/rò rỉ giữa các tập và xác minh căn cứ.

## 14. Debugging: từ một lời phàn nàn đến ca kiểm thử

**Goal: biến phản ánh riêng lẻ thành một lỗi có thể tái hiện và phòng ngừa.**

Khi người dùng báo câu trả lời sai, quy trình trong repo nên là:

1. Xác định trace/run và phiên bản, không chỉ copy câu trả lời mất ngữ cảnh.
2. Đọc query/history để biết người dùng thực sự hỏi gì.
3. Kiểm tra retrieved sources: thiếu, sai, cắt hỏng hay tương đương khác ID?
4. Đối chiếu từng nhận định có ý nghĩa trong answer với căn cứ.
5. Ghi lỗi và giả thuyết nguyên nhân; phân biệt điều quan sát được với suy đoán.
6. Tạo regression case phù hợp rồi sửa đúng thành phần.
7. Chạy trước/sau, đọc cả ca cải thiện lẫn ca thoái lui.

Với pattern bổ sung ý không đủ nguồn, thí nghiệm prompt tiếp theo có thể yêu cầu trả lời đúng phạm vi câu hỏi và chỉ thêm thông tin khi có citation trực tiếp hỗ trợ. Đó mới là giả thuyết. Chưa có bằng chứng rằng chỉ cần thêm câu này vào prompt sẽ giải quyết vấn đề; phải chạy lại bộ ca và kiểm tra có trở nên cụt hoặc bỏ điều kiện không.

Không nên sửa đồng thời prompt, k, embedding và chunking rồi gán toàn bộ cải thiện cho một yếu tố. Khi cần nhiều thay đổi, vẫn phải ghi rõ phạm vi và giới hạn kết luận nhân quả.

## 15. Kết luận: mang mục tiêu sang dự án khác

Giá trị của việc học bài Hamel không phải nhớ “pytest rồi LangSmith rồi Shiny”. Công cụ có thể đổi, nhưng các câu hỏi giữ nguyên:

- Quy tắc nào có thể xác minh nhanh và rẻ?
- Dữ liệu nào làm lộ tình huống dễ hỏng?
- Trace có đủ bằng chứng để giải thích lỗi không?
- Nhãn đúng/sai dựa vào tiêu chuẩn nào và ai đã chấm?
- Judge đáng tin đến đâu khi so với con người?
- Thay đổi có giúp tác vụ người dùng thật không?
- Dữ liệu đã review có thể tái sử dụng ra sao?

Trạng thái dự án hiện tại:

| Phần | Trạng thái |
|---|---|
| Scoped tests và sửa bug loại trùng | Đã thực hiện, có test trước/sau |
| Chạy và lưu phiên bản test/retrieval | Đã có lệnh và báo cáo; chưa có dashboard/lịch tự động |
| Trace UI/API trên LangSmith | Đã xác nhận cloud |
| Đọc trace và ghi feedback | Đã thực hành; có cả nhãn người và trợ lý, cần giữ provenance |
| Lượt năm câu tự nhiên | Đã chạy, đọc, chấm: 4 Đạt, 1 Trượt theo trợ lý |
| Judge tự động hiệu chuẩn với human | Đã thử v1–v3, ca giả lập và trace mới; còn bỏ sót ý phụ vượt nguồn, chưa có hiệu chuẩn human độc lập |
| A/B trên người dùng thật | Đã có cơ chế phân nhóm/feedback/report, mặc định tắt; chưa có người dùng hoặc kết quả |
| Fine-tuning | Đã chạy Qwen3-1.7B QLoRA pilot; kết quả pha trộn, chưa triển khai adapter vào sản phẩm |

Các bước phát triển tiếp theo và kết quả mới nhất được ghi trong nhật ký thực hành ở cuối bài. Ca thiếu định nghĩa đường đôi vẫn là một vấn đề truy xuất cần điều tra riêng. Sau mỗi thí nghiệm, kết quả có thể buộc ta thay đổi giả thuyết. Đó chính là cách eval dẫn đường cho công việc.

## Tài liệu và hiện vật trong repo

- Bài nền: [Your AI Product Needs Evals — Hamel Husain](https://hamel.dev/blog/posts/evals/index.html).
- Bài bổ sung về giao diện: [Curating LLM data](https://hamel.dev/notes/llm/finetuning/data_cleaning.html).
- `evals/PLAN.md`: kế hoạch theo thứ tự bài và goal của từng việc.
- `evals/scoped-tests.md`, `tests/test_retriever.py`: các quyết định hành vi và kiểm thử.
- `evals/rubric.md`: rubric hiện tại v3; các snapshot v1/v2 được giữ trong từng thí nghiệm.
- `evals/regular-checks.md`: nhịp chạy và cách đọc báo cáo.
- `evals/runs/dedup-before-after.md`: ví dụ metric tăng mà nội dung căn cứ không tăng.
- `evals/langsmith-tracing.md`: tích hợp, trạng thái và cách xác minh.
- `evals/runs/natural-five-20260908/`: năm câu, câu trả lời, nguồn và kết quả review thực tế.

Các đường dẫn repo là vị trí để đọc trong bản checkout; chúng không phải tài nguyên công khai trên Bear Blog. Bài không chứa API key, tài liệu corpus nguyên khối hoặc lịch sử của người dùng khác.

## Nhật ký thực hành: từ bất đồng nhãn đến lỗi truy xuất và lỗi judge

**Goal: ghi lại bằng chứng khiến mình đổi quyết định, để người đọc hiểu cách làm chứ không chỉ nhìn trạng thái cuối.**

Ở lượt pilot 10 trace, trợ lý chấm 8 Đạt/2 Trượt, còn judge cho cả 10 Đạt. Đọc lại hai bất đồng cho thấy nhãn trợ lý quá chặt: việc nguồn không viết nguyên văn nghĩa vụ chưa đủ kết luận suy luận sai; yêu cầu mang hai giấy tờ cũng không tự động có nghĩa hai giấy tờ là đủ mọi điều kiện. Rubric v2 làm rõ suy luận hợp lý và điều kiện cần/đủ. Hai nhãn được phân xử lại thành Đạt, giữ nguyên lịch sử v1. Đây là nhãn assistant, không phải human calibration.

Sau đó, 6 probe giả lập gồm cả đúng và sai giúp kiểm tra judge không chỉ cho tất cả Đạt. Trong quá trình chạy, bộ kiểm tra từ chối một câu trích đúng vì judge bọc thêm ngoặc kép. Sửa validator chỉ bỏ lớp ngoặc nếu phần bên trong thực sự có trong answer; câu trích sai vẫn bị từ chối. Kết quả cuối 3 Đạt/3 Trượt khớp kỳ vọng assistant, nhưng đây là bộ phát triển, không phải chứng minh chất lượng thực tế. [Báo cáo rubric v2](../evals/judge_experiments/20260908T100301Z/report.md).

**Goal của lượt tiếp: kiểm tra trên đầu ra RAG mới với rubric giữ nguyên.** Mười câu hỏi tự nhiên mới được chạy qua API thật, mỗi câu một session; trợ lý đọc và chấm trước judge. Cả hai đều cho Đạt 10/10. Tuy nhiên hai nhu cầu chưa được giải quyết: cấp lại IDP bị mất và hình thức IDP. Model nói thiếu căn cứ đúng với context, trong khi corpus có điều khoản cần dùng. Vì thế answer_pass không đồng nghĩa task completion. Không có ca Trượt tham chiếu thì lượt này chưa đo được khả năng judge phát hiện lỗi. [Báo cáo 10 câu mới](../evals/fresh_runs/20260908-natural10/report.md).

**Goal của bước debug: sửa đúng khâu gây thiếu căn cứ.** Câu hỏi dùng “bằng lái quốc tế” bị embedding kéo về GPLX trong nước; nguồn cần dùng đứng ngoài top 6. Chuẩn hóa tên rõ ràng thành “giấy phép lái xe quốc tế IDP” đưa cả hai nguồn lên hạng 1. Kiểm tra trước/sau trên 20 câu không giảm độ phủ gold của bộ seed; 56 tests qua. Câu hỏi gốc vẫn giữ cho generation, trace ghi thêm retrieval_query. Đây là giải pháp thuật ngữ có phạm vi, chưa chứng minh sửa được mọi cách diễn đạt. [Báo cáo retrieval](../evals/runs/idp-query-expansion/report.md).

Chạy lại RAG trả lời được hai ý chính, nhưng câu hình thức IDP thêm “chỉ dùng” tại nước tham gia Công ước Viên. Nguồn nêu nghĩa vụ trong nhóm nước đó, chưa phủ định mọi nước ngoài nhóm. Trợ lý chấm Trượt; judge v2 lại cho Đạt. Một lỗi retrieval được sửa không bảo đảm toàn câu trả lời đạt, và đồng thuận 10/10 trước đó không chứng minh judge bắt được loại lỗi mới. [Bất đồng trên output thật](../evals/runs/idp-query-expansion/judge-new-failure/report.md).

**Goal của rubric v3: phân biệt phạm vi nguồn mô tả với khẳng định loại trừ.** Nguồn nói “tại X” không mặc nhiên hỗ trợ “chỉ tại X”. Đồng thời, không chấm theo từ khóa: “chỉ tối đa 3 năm” có thể đúng khi nguồn nói “không quá 3 năm”; “ngoài X đều không được” có thể vượt nguồn dù không có chữ “chỉ”. Thí nghiệm dùng các cặp đối chứng đã gán nhãn assistant trước khi chạy, cùng câu trả lời RAG thật gây bất đồng. Những ca này từ đây là dữ liệu phát triển; vẫn cần dữ liệu mới và người chuyên môn để kiểm tra độ tin cậy ngoài các ví dụ đã xem.


Kết quả thí nghiệm v3: trên 6 probe, v2 khớp nhãn assistant 5/6, v3 khớp 6/6. Cặp “được sử dụng tại…”/“chỉ được sử dụng tại…” lần lượt được v3 chấm Đạt/Trượt. Câu “chỉ tối đa 3 năm” có nguồn hỗ trợ vẫn Đạt; câu loại trừ không dùng chữ “chỉ” vẫn bị bắt lỗi. Tuy nhiên **câu trả lời RAG đầy đủ ban đầu vẫn được judge v3 cho Đạt**, dù chứa nhận định phụ vượt nguồn. Bài học là thành công trên câu ngắn chưa bảo đảm judge đọc kỹ mọi nhận định trong câu dài.

Hai lần gọi bị lỗi kiểm tra đầu ra được lưu riêng và thử lại một lần; không tính thành nhãn chất lượng. 56 tests kỹ thuật qua. Chưa thay generation prompt, chưa tuyên bố judge đã được hiệu chuẩn. Bước đáng thử tiếp là yêu cầu đối chiếu từng nhận định trước khi tổng hợp kết luận, rồi kiểm tra trên ca khác. [Bảng đối chiếu v2/v3 và dữ liệu thí nghiệm](../evals/judge_experiments/20260908T103022Z-scope/report.md).

### Thử đối chiếu từng nhận định trước khi tổng hợp nhãn

**Goal:** giảm việc judge bỏ sót một nhận định phụ sai trong câu trả lời có ý chính đúng. Giữ rubric v3; thay cách đánh giá ở một module thí nghiệm riêng, chưa thay judge mặc định.

Module `evals/claim_judge.py` yêu cầu liệt kê các nhận định có ý nghĩa, trích đúng câu trong answer, chỉ ra nguồn được kiểm tra và đánh giá supported/unsupported/contradicted/unresolved. Code tổng hợp: có nhận định unsupported hoặc contradicted thì Trượt; có vấn đề chưa phân xử thì để chưa chấm, trừ khi đã có lỗi rõ. Những trạng thái này là chi tiết kiểm tra; nhãn chất lượng cuối vẫn Đạt/Trượt. Không yêu cầu model xuất suy nghĩ nội bộ, chỉ yêu cầu căn cứ đối chiếu ngắn.

Thí nghiệm gồm câu IDP dài ban đầu và bản bỏ khẳng định loại trừ, hai đối chứng về thời hạn IDP, cùng câu điểm dừng xe buýt đúng và bản thêm mức 20 km/h không có trong nguồn. Kỳ vọng do assistant ghi trước khi chạy. Cả judge v3 thông thường và biến thể đối chiếu từng nhận định đều nhận cùng dữ liệu, không nhận nhãn kỳ vọng.

62 tests kỹ thuật qua, gồm tổng hợp nhãn khi chỉ một ý phụ sai, trạng thái chưa phân xử, vấn đề trả lời sai yêu cầu và từ chối câu trích không tồn tại. Các kiểm tra này không chứng minh model liệt kê đủ mọi nhận định hoặc đánh giá nguồn đúng; thí nghiệm thực tế bên dưới kiểm tra một phần hành vi đó.


Kết quả thực tế: judge v3 thông thường khớp kỳ vọng assistant 6/6 trong lượt này; biến thể đối chiếu từng nhận định khớp 5/6, còn một ca chưa kết luận. Cách mới bắt được ý “chỉ dùng” và mức 20 km/h bịa thêm, đồng thời cho bản bỏ ý loại trừ Đạt. Nhưng câu đúng về điểm dừng xe buýt bị để unresolved vì lời giới hạn “chỉ áp dụng trong phạm vi nội dung tài liệu được cung cấp”. Nhận định không có con số km/h trong nguồn vẫn được chấm supported; vấn đề nằm ở disclaimer.

V3 từng bỏ sót ca IDP nhưng nay bắt được khi chạy lại, nên kết quả cũng cho thấy biến thiên giữa các lần gọi. Không thể tuyên bố cách mới tốt hơn từ lần thử này. Nếu chỉ báo 5/5 trên các ca audit quyết định được thì sẽ che đi ca abstain; cần báo cả 5/6 coverage. Chi tiết theo từng nhận định giúp debug cách chấm, nhưng cũng có thể tạo thêm chỗ chấm quá chặt. **Quyết định: giữ module mới ở mức thí nghiệm, chưa thay judge mặc định.** Bước sau cần làm rõ disclaimer và kiểm tra độ ổn định trên nhiều ca. [Bảng kết quả và audit](../evals/judge_experiments/20260908T120618Z-claims/report.md).

### Đóng băng judge và đo lặp

**Goal:** đo khả năng phân biệt Đạt/Trượt và độ ổn định thay vì tiếp tục sửa prompt sau từng bất đồng. Chọn judge v3 mặc định; biến thể claim audit chưa thay mặc định vì đã phát sinh abstain không cần thiết.

Bộ thử tiếp theo gồm 8 câu trả lời giả lập mới, 4 Đạt và 4 Trượt theo nhãn assistant, dựa trên đoạn rút gọn từ thủ tục cấp IDP trong corpus: thời hạn xử lý, đơn chưa đúng, IDP hỏng và bằng quốc gia thiếu thông tin. Đoạn nguồn được rút gọn cho thí nghiệm, không phải toàn văn điều khoản. Các ca được đóng băng trước khi gọi judge, chạy 3 lượt cùng rubric/prompt. Bộ này chưa được dùng chỉnh prompt nhưng vẫn do cùng trợ lý tạo từ chủ đề quen thuộc; không đại diện phân phối người dùng và không phải expert gold.

Sẽ báo kết quả từng lượt, precision/recall với Trượt là lớp dương, tỷ lệ abstain/lỗi kỹ thuật và số ca giữ nguyên nhãn qua ba lần chạy. Không coi 24 lần gọi là 24 câu hỏi độc lập.


Kết quả: cả ba lượt đều TP=4, FP=0, FN=0, TN=4; precision và recall theo nhãn assistant đều 100%, không abstain hoặc lỗi API/đầu ra. Tám ca giữ nguyên nhãn qua ba lần. Lệnh `python -m evals.summarize_repeats <thư-mục-thí-nghiệm>` cho phép tính lại từ dữ liệu đã lưu mà không gọi model. Công cụ báo riêng coverage và tỷ lệ bắt được lỗi trên toàn bộ ca Fail, để abstain không làm chỉ số đẹp giả. 64 tests kỹ thuật qua.

**Không suy từ kết quả này rằng judge đã hoàn hảo.** Bộ chỉ có tám câu giả lập dễ phân biệt, dựa trên một điều khoản rút gọn; ca IDP dài từng đổi nhãn vẫn là bằng chứng giới hạn. Phần thực hành Automated Evaluation đã có đủ các thao tác triển khai, đối chiếu, sửa tiêu chuẩn, kiểm tra mới và đo lặp. Phần human calibration chưa hoàn tất vì không có nhãn chuyên gia độc lập.

Quyết định vận hành: dùng judge v3 để hỗ trợ review, chưa để nó tự quyết định chất lượng pháp lý; giữ claim audit là thử nghiệm. Mỗi lần thay model/prompt/rubric phải kiểm tra lại, giữ các ca lỗi thực làm regression và bổ sung dữ liệu mới. Đây là điểm dừng hợp lý cho vòng học kỹ thuật hiện tại, không phải tuyên bố hết việc đánh giá. [Báo cáo đo lặp và giới hạn](../evals/judge_experiments/20260908-stability/report.md).

## Level 3 thực hành: chuẩn bị A/B, chưa có kết quả người dùng

**Goal:** đo thay đổi có giúp người dùng giải quyết câu hỏi, thay vì chỉ tăng điểm offline. Thí nghiệm chọn A là retrieval trước chuẩn hóa IDP, B là retrieval có chuẩn hóa; các thành phần khác giữ nguyên.

Ứng dụng đã có cơ chế phân nhóm theo session ID và experiment ID, cố định nhóm trong phiên. Chỉ câu có tên IDP được chuẩn hóa mới được ghi nhận vào thí nghiệm. Câu hỏi gốc, variant và truy vấn retrieval được nối với trace; kết quả local lưu response ID, mã băm phiên, nhóm, thời gian và mode. UI hỏi bằng tiếng Anh “Did this answer help resolve your question?” với Yes/No; không hiển thị nhóm và không biến phản hồi này thành nhãn đúng luật.

Kế hoạch định trước dùng câu trả lời đủ điều kiện đầu tiên mỗi phiên làm đơn vị phân tích. Báo tỷ lệ phiên xác nhận hữu ích cùng tỷ lệ phản hồi và tỷ lệ hữu ích trong nhóm có phản hồi; thiếu phản hồi không được gán No. Báo thêm latency p95 và tỷ lệ evidence-only. Chưa triển khai chỉ số hỏi lại; không suy hỏi tiếp là thất bại. API lỗi trước khi ghi nhận response chưa nằm trong cơ sở dữ liệu thí nghiệm, nên cần theo dõi lỗi dịch vụ riêng.

**Trạng thái: sẵn sàng kiểm tra kỹ thuật, mặc định tắt.** `RAG_AB_ENABLED=true` bật khi khởi động API; chưa bật thu thập thực tế. Kế hoạch là pilot khả thi 14 ngày với người dùng tình nguyện, phải ghi ngày bắt đầu/kết thúc trước khi chạy; chưa xác định lịch và chưa có người tham gia. Không dừng sớm vì số liệu đang đẹp, không tuyên bố một nhóm thắng khi chưa đủ dữ liệu. Pilot này chưa phải phép thử có tính toán cỡ mẫu để khẳng định hiệu quả.

69 tests qua, gồm phân nhóm ổn định, chọn đúng retrieval của A/B, lưu feedback không nhân đôi và báo thiếu phản hồi. Đã kiểm tra luồng UI bằng phản hồi mạng giả lập; không ghi test đó thành feedback người dùng. Lệnh `python -m evals.ab_report` hiện trả `no_data`. Do đó không có uplift, mức ý nghĩa thống kê hoặc kết quả A/B thực tế để báo cáo. Cơ chế chọn phiên có thể bị người dùng reset hoặc API client tự đặt ID; đây là pilot local, chưa phải hạ tầng thí nghiệm công khai hoàn chỉnh.

[Kế hoạch A/B và cách chạy](../evals/ab-plan.md). Bước tiếp theo để đạt goal là tuyển người dùng thực, chốt lịch trước khi bật, rồi thu thập kết quả. Assistant có thể xây và kiểm tra cơ chế, nhưng không thay thế hành vi người dùng bằng nhãn AI.

## Bổ sung từ Jason Liu: kế hoạch đánh giá riêng search và answering

**Goal:** khi fine-tune Qwen3-1.7B, biết kết quả thay đổi do khả năng dùng nguồn của model hay do retrieval. Sau khi đọc [Levels of Complexity: RAG Applications](https://jxnl.github.io/blog/writing/2024/02/28/levels-of-complexity-rag-applications/), mình đã thêm phần bổ sung vào [plan](../evals/PLAN.md). Đây không phải các bước Hamel viết trong bài gốc.

Kế hoạch ưu tiên hai phép thử: câu hỏi kèm nguồn đúng cố định để đo generation, và cùng câu hỏi qua retrieval thật để đo end-to-end. Chia dữ liệu trước khi tạo biến thể, giữ test riêng và xử lý nguồn PDF/DOCX tương đương. Đo Recall@K/Precision@K ở nhiều K với phạm vi nhãn rõ ràng; một chunk sinh ra câu hỏi chưa phải danh sách đầy đủ các nguồn liên quan. MRR là metric bổ sung repo đã có, không gán cho Jason như một yêu cầu cụ thể của bài.

Sau đó tách nguồn được đưa vào context với nguồn thực sự được trích, báo cáo lỗi theo chủ đề và năng lực. Cosine score chỉ dùng tìm ca đáng đọc, không coi là xác suất đúng. Reranker, nhiều truy vấn và clustering được hoãn đến khi có dữ liệu chứng minh cần thiết.

**Trạng thái tại thời điểm lập kế hoạch: chưa triển khai và chưa fine-tune; kết quả cập nhật ở nhật ký Qwen phía dưới.** Thứ tự tiếp theo là chuẩn bị dữ liệu, đo baseline Qwen, tuyển chọn dữ liệu rồi mới huấn luyện và so trước/sau.

## Bắt đầu vòng Qwen: kiểm kê, chia dữ liệu và chuẩn bị baseline

**Goal:** so sánh một model nhỏ trước/sau fine-tune trong điều kiện giữ nguyên, để biết chất lượng dữ liệu có cải thiện hành vi dùng nguồn không. Chọn Qwen3-1.7B thay vì T5-small cho thử nghiệm RAG tiếng Việt; GPT-5.4 mini vẫn giữ nguyên trong ứng dụng.

Kiểm kê ban đầu gồm bộ seed 10 câu, 10 trace pilot và 10 câu tự nhiên đã chạy. Các tập đã xem được giữ làm dữ liệu phát triển/debug, không tự biến nhãn assistant thành expert gold. Bộ pilot mới dùng các đoạn nguồn đã đối chiếu và đáp án do assistant tuyển chọn: 16 train, 5 dev, 6 test. Chia theo văn bản: 12/2017 cho train, 29/2015 cho dev, 31/2019 cho test; biến thể câu hỏi chỉ tạo trong train. Bộ nhỏ và lệch chủ đề, chưa có so sánh/multi-turn; đọc bảng chỉ xuất hiện ở test. Những hạn chế này được lưu trong manifest để không gọi đây là bộ đánh giá hoàn chỉnh.

Nguồn đúng cố định kiểm tra generation; bảy câu có căn cứ còn được chạy retrieval thật và đóng băng context cho chế độ end-to-end. Các ca cố tình không có nguồn chỉ thuộc phép thử fixed-context. Script ghi chunk bị bỏ do ngân sách input, không âm thầm cắt dữ liệu. Retrieval report đo tìm lại bằng chứng đã biết tại K=1,3,6,10; chưa báo Precision@K vì nguồn không khớp có thể vẫn liên quan. Tách log retrieved/cited/invalid citations đã được triển khai; citation tồn tại không chứng minh nội dung đúng.

Môi trường RAG cũ dùng PyTorch CPU. Mình tạo `.venv-ft` riêng với Python 3.12 và CUDA để dùng RTX 4060 Laptop 8 GB; quá trình tải thư viện gặp timeout từ NVIDIA nên đổi sang gói PyPI. Qwen snapshot đã tải về và được ghim theo đường dẫn revision. Những việc này là chuẩn bị thực thi, chưa phải kết quả fine-tuning. [Dữ liệu và cách chạy](../finetune/README.md).

### Đã chạy baseline → QLoRA → so trước/sau

**Goal:** kiểm chứng bằng kết quả giữ riêng, không suy rằng train loss giảm thì fine-tuning thành công.

Môi trường GPU đã cài thành công. Qwen3-1.7B snapshot `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` chạy NF4 4-bit/BF16, non-thinking, greedy, tối đa 192 token đầu ra. Adapter QLoRA rank 8 trên q_proj/v_proj, alpha 16, dropout 0,05; learning rate 1e-4, 3 epoch, batch 1 và tích lũy 4 bước. Cấu hình này được chốt trước khi nhìn kết quả, không chọn checkpoint theo test. Mỗi giai đoạn có 18 output: 5 dev, 6 test fixed-context và 7 end-to-end dùng lại các câu có căn cứ. Đây không phải 18 câu độc lập.

Loss train giảm 2,25 → 1,85 → 1,49. Judge v3 cho kết quả sau khi xử lý một lần lỗi định dạng bằng retry có lưu lịch sử:

| Phép thử | Trước fine-tune | Sau fine-tune |
|---|---|---|
| Dev, nguồn đúng cố định | 5/5 Đạt | 4/5 Đạt |
| Test, nguồn đúng cố định | 4/6 Đạt | 5/6 Đạt |
| End-to-end, retrieval thật | 3/7 Đạt | 3/7 Đạt |

Các nhãn là LLM judge, không phải chuyên gia; trợ lý cũng đối chiếu riêng ba tình huống trước/sau. Câu qua trường học sửa được kết luận ngược nguồn. Nhưng ca không có nguồn về lý do không cấp IDP lại chuyển từ từ chối phù hợp sang câu trả lời có `[1]` không tồn tại. Câu hỏi tốc độ đúng 100 km/h vẫn sai: trước nói 100 m, sau trả lời sang 60 km/h và 35 m, trong khi nguồn cho 70 m. Như vậy có cải thiện một hành vi và hồi quy hành vi khác.

**Quyết định: chưa có bằng chứng fine-tuning cải thiện tổng thể.** Adapter 6,2 MB được lưu riêng, chưa đưa vào ứng dụng; GPT-5.4 mini đang dùng không bị thay. Bộ train chỉ 16 mẫu, thiếu đọc bảng và tình huống đa dạng nên đây là vòng học cơ chế, chưa phải bộ huấn luyện sản phẩm. Kết quả end-to-end không tăng cũng nhắc lại rằng fine-tuning generation không tự sửa retrieval.

Dữ liệu, hash, cấu hình, loss, mọi output, nhãn judge và báo cáo theo topic/capability đều được lưu. Không output nào chạm giới hạn sinh mà thiếu EOS trong lượt này. 71 tests kỹ thuật qua. [Báo cáo trước/sau](../finetune/runs/pilot-v1/report.md), [manifest dữ liệu](../finetune/data/manifest.json), [cách tái chạy](../finetune/README.md).

### Phần plan còn mở sau pilot

Đã hoàn thành một vòng pilot có thể tái chạy, chưa đánh dấu toàn bộ kế hoạch là hoàn tất. Còn thiếu relevance review đủ để báo Precision@K; equivalence nguồn cần vượt mức khớp văn bản; dữ liệu comparison/multi-turn và đọc bảng trong train; bộ test đa dạng hơn và nhãn chuyên môn. A/B vẫn chờ người dùng thật. Reranker và clustering không triển khai chỉ để lấp checklist; cần lỗi quan sát được và phép đo phù hợp trước khi thêm.
