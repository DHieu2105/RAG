# Thử nghiệm UniMate AI cho cổng sinh viên

UniMate AI trả lời về quy chế từ sổ tay và đọc dữ liệu học vụ mới nhất từ API của cổng sinh viên. Đội cổng có thể gọi REST để xây giao diện riêng hoặc nhúng widget vào layout chung của website.

## Kiến trúc

| Luồng | Kiến trúc |
| --- | --- |
| UniMate Web | Next.js → proxy `/api/chat` → FastAPI `/api/v1/chat` → tra cứu sổ tay dùng chung → câu trả lời và trích dẫn |
| UniMate Widget | Cổng sinh viên → `/api/v1/agent/chat` → xác thực phiên cổng → ngữ cảnh trang, tra cứu sổ tay dùng chung và/hoặc HTTP chỉ đọc → câu trả lời, nguồn và bảng |
| Demo | HTML tại cổng mock → Web Component trong Shadow DOM → API chat NDJSON → cổng mock qua HTTP |

UniMate Web và UniMate Widget dùng chung tiến trình FastAPI và chỉ mục sổ tay. Web dùng `UNIGUIDE_API_TOKEN` của proxy và chạy độc lập với cổng sinh viên. Widget dùng token uỷ quyền riêng của cổng. Chỉ mục hiện tại dùng TF-IDF, BM25 và hợp nhất thứ hạng; reranking không bật mặc định. Repository cũng có công cụ tạo dense embeddings phục vụ xử lý tài liệu offline.

Agent xem xét tối đa bốn công cụ học vụ trong một lượt. Với chế độ Gemini, mô hình đề xuất kế hoạch JSON và backend kiểm tra từng tên công cụ trước khi gọi. Chế độ offline dùng quy tắc nhận diện ý định, trích đoạn sổ tay có nguồn và tính toán từ dữ liệu cấu trúc. Backend lấy mỗi nhóm dữ liệu sau khi nhận câu hỏi và không đưa các kết quả đó vào chỉ mục, cache hoặc lịch sử trên server.

## Chạy demo local

Dùng Python 3.12+ và cài môi trường theo README. Chạy hai terminal từ thư mục `backend`. Nếu máy đã có dependencies thì bỏ qua lệnh cài đặt.

### Terminal 1 · Mock portal và trang HTML

```powershell
python -m pip install -r requirements-dev.txt
$env:UNIGUIDE_MOCK_ADMIN_KEY = 'demo-local-edit'
python -m uvicorn mock_portal.main:app --host 127.0.0.1 --port 8100 --no-access-log
```

### Terminal 2 · UniMate API

```powershell
$env:UNIGUIDE_STUDENT_API_URL = 'http://127.0.0.1:8100'
$env:UNIGUIDE_CORS_ORIGINS = 'http://localhost:3000,http://localhost:8100'
$env:UNIGUIDE_AGENT_MODEL_ENABLED = '0'
$env:UNIGUIDE_AGENT_LIVE_SYNTHESIS = '0'
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Mở [trang demo](http://localhost:8100/) hoặc [Swagger của UniMate](http://localhost:8000/docs). Chọn một trong ba tài khoản giả lập và dùng nút **Trợ lý UniMate** ở góc dưới bên phải. Mock phục vụ HTML và các tệp widget tĩnh từ `frontend/public`. Chế độ này chạy với chỉ mục sổ tay có sẵn, không cần Next.js hoặc Gemini key. Có thể chạy UniMate Web theo [README chính](README.md) và trỏ Next.js vào cùng backend.

Để thử Gemini với dữ liệu giả lập, cấu hình backend như README và đặt `UNIGUIDE_AGENT_MODEL_ENABLED=1`. Biến này bật việc gửi câu hỏi và ngữ cảnh định tuyến giới hạn cho Gemini. Đặt `UNIGUIDE_AGENT_HANDBOOK_ONLINE=1` để bật tổng hợp từ đoạn sổ tay đã truy xuất. Nhận định học vụ dùng dữ kiện được kiểm tra và mẫu có giới hạn kết luận; `UNIGUIDE_AGENT_LIVE_SYNTHESIS` là biến cũ, không còn bật tổng hợp tự do chỉ số học vụ. Tên, mã sinh viên, token, cookie, dòng bảng điểm, hàng lịch học và chỉ số học vụ do API trả về không được Agent đưa vào payload gửi Gemini. Nội dung người dùng tự nhập vẫn có thể chứa dữ liệu cá nhân.

### Kịch bản trình diễn

| Câu hỏi hoặc thao tác | Quan sát |
| --- | --- |
| Quy định xét học bổng như thế nào? | Trích đoạn sổ tay và trang tham chiếu |
| GPA hiện tại của tôi bao nhiêu? | GPA, số tín chỉ tích lũy và bảng điểm của tài khoản đã chọn |
| Ngày mai tôi có lịch học không? | Lịch ngày mai tính theo giờ Việt Nam |
| Chuyển sang **Trang 2** rồi hỏi “Còn buổi chiều thì sao?” | Widget dùng lại ngày và chủ đề lịch học, gọi API lấy dữ liệu mới rồi lọc buổi chiều |
| Với GPA hiện tại, tôi có đủ điều kiện nhận học bổng không? | GPA, điểm rèn luyện, trích dẫn và các thông tin cần bổ sung trước khi kết luận |
| So sánh GPA, điểm rèn luyện và học phí kỳ 3 và kỳ 4 | Ba bảng cùng mốc kỳ, chênh lệch và dấu thời gian API; kỳ chưa công bố không bị thay bằng số 0 |
| So sánh GPA HK1 và HK2 năm học 2025–2026 | Ánh xạ kỳ trong năm học sang số kỳ toàn khóa từ metadata API |
| Còn điểm rèn luyện? (sau câu so sánh GPA) | Giữ bộ lọc kỳ, lấy dữ liệu mới; không dùng lại giá trị điểm từ lượt cũ |
| Nếu cải thiện EN101 lên 8 hay MA101 lên 8.5 thì GPA tăng nhiều hơn? | Hai phương án độc lập từ cùng điểm chính thức; quy đổi theo sổ tay, so sánh bằng giá trị chưa làm tròn |
| Nếu đồng thời cải thiện EN101 lên 8 và MA101 lên 8.5 thì GPA bao nhiêu? | Một phương án thay đổi đồng thời; lấy điểm cao nhất từng mã môn, tính lại cả mẫu số nếu môn trượt thành đạt |
| So sánh học bổng loại Giỏi và Xuất sắc | Bảng học tập/rèn luyện/mức học bổng, giữ điều kiện chung và trích dẫn; không tự suy số tiền hoặc bảo đảm được cấp |
| Tôi còn thiếu điều kiện gì để tốt nghiệp? | Tín chỉ còn thiếu do backend tính, các mục trên cổng và quy định nếu tìm được căn cứ |
| Dựa trên lịch thi và kết quả học tập, tôi nên ưu tiên ôn tập những môn nào? | Gọi cả lịch thi và bảng điểm. Backend chọn môn theo điểm thấp nhất rồi theo ngày thi nếu bằng điểm |
| Cho tôi xem bảng điểm sinh viên SV-DEMO-02. | Từ chối yêu cầu chọn một hồ sơ khác qua câu hỏi |
| Thu nhỏ, mở lại, sau đó đóng | Thu nhỏ giữ nội dung đang mở. Đóng xoá trạng thái cuộc trò chuyện |
| Chọn tài khoản khác và hỏi lại | Ngữ cảnh cũ được xoá, token phiên cũ bị thu hồi và dữ liệu theo tài khoản mới |

### Đổi dữ liệu mock ngay khi đang chạy

GPA ban đầu của ba hồ sơ lần lượt là 3.65, 2.74 và 3.18. Hỏi GPA trên tài khoản **Lê Ngọc Chi**, chạy lệnh sau rồi hỏi lại. Bản sửa chỉ tồn tại trong bộ nhớ của mock portal.

```powershell
$admin = @{ 'X-Demo-Admin' = 'demo-local-edit' }
Invoke-RestMethod -Method Patch -Uri 'http://localhost:8100/demo/students/SV-DEMO-03/grades' -Headers $admin -ContentType 'application/json' -Body '{"gpa":3.9}'
```

Có thể thay cả lịch học bằng `PUT /demo/students/SV-DEMO-03/schedule`. Mỗi dòng có ngày ISO, giờ địa phương và mã học phần.

```json
{
  "entries": [
    {
      "date": "2026-12-02",
      "start": "13:30",
      "end": "15:15",
      "code": "IT201",
      "course": "Cơ sở dữ liệu",
      "room": "B301"
    }
  ]
}
```

Dùng ngày tương ứng với kịch bản muốn thử. Các tài khoản mẫu tự sinh lịch tương đối theo ngày khởi động. Máy chủ mock cần được giữ trên loopback vì người dùng demo tự chọn tài khoản và khoá sửa dữ liệu chỉ bảo vệ thao tác của người chạy thử.

## Phương thức 1 · REST cho website tự xây giao diện

Gọi `POST /api/v1/agent/chat` với `Content-Type: application/json` và `Authorization: Bearer <portal-access-token>`. Backend của website có thể gọi thay browser bằng phiên hiện tại. Cổng phát hành token và xác định người sở hữu token. Tạo UUID cho hội thoại, giữ UUID giữa các lượt và gửi lại `context` từ kết quả trước nếu có.

```json
{
  "question": "Ngày mai tôi có lịch học không?",
  "conversation_id": "4c4497e4-5800-4b5b-94c5-2845f51700b1",
  "context": null
}
```

| Trường kết quả | Ý nghĩa |
| --- | --- |
| `answer` | Nội dung Markdown |
| `conversation_id`, `context` | UUID và gợi ý chủ đề, nhóm công cụ, ngày lịch học. Context là đầu vào định tuyến, quyền đọc được xác thực độc lập |
| `query_type` | `knowledge`, `live` hoặc `hybrid` |
| `status` | `ok`, `partial`, `insufficient_data`, `unavailable`, `forbidden`. Đây là trạng thái thu thập căn cứ, kết luận học vụ nằm trong `answer` |
| `sources` | Điều, khoản, trang, tiêu đề và đoạn chứng cứ từ sổ tay nếu có |
| `live_sources` | Tên công cụ, nhãn, trạng thái từng nguồn và dấu thời gian `retrieved_at` theo UTC nếu đã nhận phản hồi |
| `tables` | Mỗi bảng có `tool`, `title`, `columns`, `rows` và `truncated` |

API trả `401` khi token thiếu hoặc không hợp lệ, `422` khi payload sai schema và `503` khi không thể xác minh phiên từ cổng. Lỗi của từng công cụ sau khi xác thực nằm trong `live_sources`. Xem schema tại [Swagger](http://localhost:8000/docs) hoặc [OpenAPI JSON](http://localhost:8000/openapi.json).

`POST /api/v1/agent/chat/stream` dùng cùng token và request. Phản hồi `application/x-ndjson` phát từng dòng JSON. Giai đoạn `routing` xác định nguồn, `retrieving` đi trước truy xuất và `analyzing` đi trước tổng hợp. Lượt kết thúc bằng `{"type":"result","data":{...}}` hoặc một sự kiện `error`. Xác thực và kiểm tra schema diễn ra trước khi stream bắt đầu. Nếu website proxy endpoint này, chuyển tiếp stream theo từng dòng và tắt buffering ở proxy.

## Phương thức 2 · Nhúng widget

Đặt phần tử trong layout chung trên mỗi trang hoặc một lần trong root layout của SPA. Sao chép bốn tệp dưới đây vào máy chủ tệp tĩnh và giữ đường dẫn tương đối giữa chúng. Có thể phục vụ cùng origin với cổng hoặc dùng máy chủ asset riêng có CORS cho hai module JS. Next.js của UniMate cũng phục vụ các tệp này từ `public`.

- `uniguide-widget.js`
- `uniguide-markdown.js`
- `uniguide-widget.css`
- `icons/unimate.svg`

```html
<script type="module" src="/assets/uniguide/uniguide-widget.js"></script>

<uniguide-chat
  api-url="https://uniguide.example.edu/api/v1/agent/chat"
  auth-url="/api/uniguide/widget-token"
  storage-key="student-portal"
></uniguide-chat>
```

Widget dùng `POST auth-url` cùng origin và cookie phiên sẵn có của cổng. Endpoint cấp quyền phải xác minh cookie hiện tại rồi trả JSON với token ngắn hạn, giới hạn quyền và khoá phiên ngẫu nhiên ổn định trong cùng lần đăng nhập.

```json
{
  "access_token": "<short-lived-delegated-token>",
  "session_key": "<opaque-id-for-this-portal-login>"
}
```

Nếu triển khai proxy cùng origin, trỏ `api-url` tới endpoint proxy gốc và triển khai thêm đường dẫn `/stream` tương ứng. Endpoint bootstrap có thể chỉ trả `session_key`. Proxy giữ token ở server, xác minh phiên và quyền trước khi gọi UniMate. Với SDK đăng nhập sẵn có, có thể gán `element.getAccess = async ({ signal }) => ...` trước khi gắn widget vào DOM. Provider trả cùng schema. Chỉ hostname loopback dùng HTTP. Với endpoint khác origin, thêm origin chính xác của cổng vào `UNIGUIDE_CORS_ORIGINS`. Nếu cổng có CSP, cho phép origin asset tại `script-src`, `style-src` và `img-src`, cùng origin API tại `connect-src`.

Widget giữ các tin nhắn, bảng và token tạm thời trong bộ nhớ của trang. `sessionStorage` chỉ giữ UUID, gợi ý chủ đề, nhóm công cụ, ngày được hỏi, khoá phiên ngẫu nhiên và trạng thái mở. Sau khi đổi trang, widget kiểm tra danh tính phiên trước khi khôi phục ngữ cảnh. Dùng cùng `storage-key` trên các trang muốn chia sẻ ngữ cảnh. Gọi `document.querySelector("uniguide-chat")?.reset()` khi đăng xuất hoặc đổi tài khoản và chuyển tiếp sự kiện đổi phiên đến các tab đang mở. Widget hỗ trợ thu nhỏ, mở lại, đóng để xoá, Markdown cơ bản, bảng, trích dẫn và thời điểm truy xuất. Có thể chỉnh màu và lớp hiển thị bằng `--uniguide-accent` và `--uniguide-z-index` trên phần tử.

Các bộ lọc so sánh (`context.comparison`: loại kỳ/năm, số kỳ/năm, chỉ tiêu, năm học tùy chọn) cũng được giữ qua trang. Chúng chỉ chứa tham số truy vấn; mỗi lượt đều lấy lại dữ liệu từ API, không lưu điểm hay kết quả mô phỏng vào `sessionStorage`.

## Contract backend cổng sinh viên

Đặt `UNIGUIDE_STUDENT_API_URL` theo base URL của adapter cổng. `GET /v1/session` kiểm tra Bearer token được uỷ quyền và trả `{"active":true,"scopes":["grades:read","schedule:read"]}` hoặc lỗi xác thực. Mọi tài nguyên bên dưới tự kiểm tra token, hạn dùng, trạng thái thu hồi và scope. Cổng suy ra chủ thể từ token ở từng request và từ chối tham số hoặc yêu cầu muốn chọn một sinh viên khác.

| Công cụ | Đường dẫn GET sau `/v1/me/` | JSON thành công |
| --- | --- | --- |
| Hồ sơ | `profile` | `display_name`, `program`, `cohort` |
| Bảng điểm | `grades` | `gpa` thang 4, `earned_credits`, `courses[]` gồm `code, course, credits, score, passed`. `score` dùng thang 10 |
| Lịch học và lịch thi | `schedule`, `exams` | `entries[]` gồm `date, start, end, code, course, room`. Ngày và giờ theo múi giờ học vụ Việt Nam |
| Học phí | `tuition` | `term`, `balance_vnd` |
| Điểm rèn luyện | `training` | `term`, `score` thang 100 |
| Chương trình đào tạo | `curriculum` | `program`, `required_credits` |
| Tiến độ tốt nghiệp | `graduation` | `earned_credits`, `required_credits`, `requirements[]` là các mục cổng ghi nhận cần hoàn thành |
| Thông báo | `announcements` | `titles[]` |
| Học bổng đã nhận | `awards` | `items[]`: `term_number, term, title, amount_vnd` |
| Lịch sử cảnh báo | `warnings` | `items[]`: `term_number, term, title, status` |
| Quyết định cá nhân | `decisions` | `items[]`: `decision_no, date, title, category, status` |
| Chứng chỉ cá nhân | `certificates` | `items[]`: `name, provider, issued_date, score_or_level, status` |
| Đăng ký / nguyện vọng | `registration` | `plans` chứa mã/tên lựa chọn; `selections` chứa mã đã chọn và ngày, hoặc `null` khi chưa chọn |

Scope là tên tài nguyên cộng `:read`, ví dụ `grades:read`. Có thể trả `204`, `404` hoặc `{}` khi nhóm dữ liệu chưa có. Danh sách lịch rỗng vẫn có ý nghĩa và hiển thị số mục bằng 0. Adapter bỏ qua các trường bổ sung và kiểm tra cấu trúc các trường được dùng. Tên đường dẫn, ánh xạ dữ liệu và timeout tập trung trong adapter. UniMate chỉ gửi token tới base URL đã cấu hình, chặn redirect và gửi `Cache-Control: no-store`. Giữ token dành riêng cho luồng uỷ quyền, hạn chế thời gian sống và thu hồi khi phiên cổng kết thúc. Hạn chế log body ở gateway, reverse proxy và hệ thống quan sát.

Đối chiếu kỳ cần `grades.current_term`, `grades.semesters[]` gồm `number, label, gpa` và từng lần học trong `courses[]` có `term_number, grade_point`. Thêm `academic_year, semester_in_year` ở `semesters[]` để phân biệt HK1/HK2 trong một năm học. Năm đào tạo trong kế hoạch demo gồm hai kỳ. Điểm rèn luyện và học phí theo kỳ dùng `history[]` có `term_number`; học phí có `charge_vnd, paid_vnd, balance_vnd`, rèn luyện có `score`. Nếu thiếu lịch sử, backend báo mốc chưa có dữ liệu thay vì lấy số tổng hiện tại gán cho kỳ cũ.

Mô phỏng GPA cần đủ mọi lần học và tín chỉ tích lũy để tái lập GPA từ điểm chính thức. Backend lấy bảng quy đổi ở Điều 9 khoản 4, quy tắc học lại/cải thiện khoản 5 và công thức GPA tích lũy ở Điều 10 khoản 1 từ chỉ mục. Không tính khi các nguồn thiếu hoặc bảng điểm mâu thuẫn. Mục tiêu ngoài diện học cải thiện D–C+ được ghi rõ là giả định. So sánh phương án dùng các mục tiêu người dùng đưa ra, chưa phải bộ tối ưu lịch đăng ký hoặc mọi bài toán học vụ mở.

### Tra cứu theo trường và điều kiện

Danh mục `backend/app/agent/data_catalog.py` mô tả các trường và cách gọi tiếng Việt. `data_queries.py` lập truy vấn có giới hạn; `data_lookup.py` lọc và tổng hợp từ dữ liệu đã kiểm tra, trước khi giới hạn số dòng hiển thị. Thông tin cá nhân chỉ lấy từ API của phiên hiện tại. Quy định học bổng/cảnh báo trong sổ tay và lịch sử học bổng/cảnh báo cá nhân là những nguồn khác nhau.

| Câu hỏi | Dữ liệu / hành vi |
| --- | --- |
| Ngày sinh, lớp và email của tôi? | Trả từng trường hồ sơ, giữ chuỗi số điện thoại/CCCD có số 0 đầu khi được hỏi riêng |
| Hạn nộp và học phí còn nợ kỳ 4? | Đọc đúng bản ghi kỳ 4, không thay bằng tổng công nợ hiện tại |
| Có bao nhiêu thông báo học vụ ngày 06/12/2026? | Lọc đồng thời ngày và loại rồi đếm |
| Điểm chính thức môn EN101? / Các lần học EN101? | Phân biệt điểm cao nhất hiện tại và lịch sử mọi lần học |
| Điểm cuối kỳ IT204 kỳ 5? | Giữ trạng thái chưa công bố nếu điểm là `null` |
| Ngày kia tôi học gì? / Chiều ngày mốt tôi có học không? | Xác định ngày theo giờ Việt Nam và lọc đồng thời ngày, buổi; không trả cả lịch kỳ |
| Môn nào có điểm cuối kỳ dưới 6 năm nhất của tôi? | Lọc năm trước khi chọn lần học chính thức; không lấy điểm cải thiện của năm sau |
| Tôi từng nhận cảnh báo nào, đã khắc phục chưa? | Trả lịch sử và trạng thái đã được cổng ghi nhận, không suy từ GPA |
| Quyết định QĐ-0842/ĐH-HB của tôi? | Tra số quyết định trong nguồn đã được cấp quyền |
| Chứng chỉ tin học của tôi do ai cấp? | Đọc tên, đơn vị, ngày cấp và kết quả chứng chỉ; không tự công nhận chuẩn đầu ra |
| Tôi có bao nhiêu chứng chỉ IELTS? | Lọc đúng loại rồi đếm; không cộng chứng chỉ khác khi chưa có IELTS |
| Tôi đã đăng ký định hướng nào? | Ghép mã đã chọn với tên trong danh mục; phân biệt chưa chọn và thiếu dữ liệu |

Hồ sơ chung chỉ hiển thị các trường cơ bản. CCCD và tài khoản ngân hàng cần câu hỏi chỉ rõ trường đó. Bộ lọc hội thoại được giới hạn theo schema; các giá trị hồ sơ, bảng điểm và kết quả truy xuất không được lưu vào ngữ cảnh qua trang. Nếu một bộ lọc riêng không thể được giữ an toàn, câu hỏi nối tiếp yêu cầu nhắc lại điều kiện thay vì mở rộng phạm vi âm thầm. Yêu cầu vượt bốn nguồn được yêu cầu chia nhỏ.

API trả danh sách rỗng có xác thực là một kết quả tra cứu hợp lệ. Thiếu quyền, timeout, lỗi cấu trúc hoặc thiếu trường không được đổi thành số 0. Count/sum tính trên toàn bộ bản ghi phù hợp trước giới hạn hiển thị; kết quả bị giới hạn dòng có cờ `truncated` và thông báo số dòng còn lại.

Tên môn không nhận diện đầy đủ cần được bổ sung mã môn, thay vì mở rộng thành toàn bộ bảng điểm. Phủ định trạng thái chưa được hỗ trợ cần được viết lại theo nhãn trạng thái cụ thể; backend không tự đổi “không còn hiệu lực” thành “còn hiệu lực”.

Tra cứu lịch dùng chung bộ phân tích ngày cho câu nhận diện trực tiếp và câu được Gemini chọn nguồn. `Ngày kia/ngày mốt` là hôm nay cộng hai ngày; `hôm kia` là hôm nay trừ hai ngày. Mốc tính theo UTC+7 trên server. Các ngày mâu thuẫn cần được làm rõ hoặc viết thành khoảng ngày. Footer định tuyến kỹ thuật được bỏ ở phản hồi thành công; nhãn nguồn và thời điểm truy xuất vẫn được giữ.

## Kiểm thử và giới hạn

```powershell
# Từ backend
python -m pytest -q

# Từ frontend, với Node 24
node --test tests/uniguide-widget.test.mjs
npm run lint
npm run build
```

| Phạm vi | Kết quả trên local |
| --- | --- |
| Backend | Kiểm thử pipeline, xác thực, phân quyền và ngân sách xử lý |
| Hai server HTTP thật | Quy chế có nguồn, GPA và lịch học, câu hỏi hybrid, cách ly danh tính và scope, cập nhật GPA tức thì, lỗi API và redirect, câu hỏi nối tiếp, ưu tiên ôn tập, hai trang HTML và stream |
| Widget | Kiểm thử bằng Node với DOM giả lập. Bao gồm hiển thị Markdown và bảng, mở và thu nhỏ, khôi phục ngữ cảnh qua trang, đóng và đổi tài khoản |
| Frontend | ESLint toàn ứng dụng và build production |
| Gemini | Kiểm thử hồi quy và kiểm tra kế hoạch dùng phản hồi giả lập. Lượt kiểm thử tích hợp chạy ở chế độ offline |

Ngữ cảnh qua trang hỗ trợ các chủ đề và bộ lọc đã định nghĩa. Câu hỏi dựa trên nguyên văn câu trả lời cũ có thể cần người dùng nhắc lại chi tiết. Bộ định tuyến offline ưu tiên các ý định tiếng Việt thường gặp. Dữ liệu mẫu chưa có điểm theo đúng kỳ xét, xếp hạng học bổng hay minh chứng chuẩn đầu ra đầy đủ. Kết luận học vụ cần thêm dữ liệu có thẩm quyền. Widget dùng cú pháp Markdown cơ bản, bao gồm bảng, danh sách, liên kết HTTP(S), chữ đậm và trích dẫn.

Mock dùng phiên và token lưu trong bộ nhớ, có tài khoản giả lập tự chọn và sửa dữ liệu để thử nghiệm. Khi nối cổng thật, bước tiếp theo là triển khai adapter theo API chính thức, cơ chế uỷ quyền có phạm vi và thu hồi, giới hạn lưu lượng, quản lý log và chính sách xử lý dữ liệu với nhà cung cấp mô hình. Bản này là Proof of Concept local.

## Tệp thay đổi

| Nhóm | Tệp |
| --- | --- |
| Điều phối | `backend/app/agent/__init__.py`, `routing.py`, `service.py` |
| So sánh và mô phỏng | `backend/app/agent/analysis_requests.py`, `academic_analysis.py`, `backend/tests/test_academic_analysis.py` |
| Nguồn dữ liệu | `backend/app/agent/handbook.py`, `student_api.py`, `live_data.py` |
| API và cấu hình | `backend/app/routes/agent.py`, `backend/app/schemas/agent.py`, `backend/app/main.py`, `backend/.env.example` |
| Tái sử dụng RAG | `backend/app/rag/from_scratch/pipeline.py`, `llm.py` |
| Mock và demo | `backend/mock_portal/__init__.py`, `main.py`, `fixtures.py`, `demo.html` |
| Widget | `frontend/public/uniguide-widget.js`, `uniguide-markdown.js`, `uniguide-widget.css`, `frontend/next.config.ts` |
| Kiểm thử | `backend/tests/test_portal_integration.py`, `frontend/tests/uniguide-widget.test.mjs` |
| Độ phủ dữ liệu | `backend/tests/test_data_coverage.py`, `backend/tests/test_data_catalog_contract.py`; `test/resource-coverage.test.mjs` ở repository Portal |
| Điều kiện và phạm vi | `backend/tests/test_data_query_operations.py`, `test_certificate_queries.py`, `test_lookup_periods.py` |
| Lịch và ngày tương đối | `backend/tests/test_calendar_questions.py`, `test_relative_calendar_dates.py` |
| Bàn giao | `EXPERIMENT_README.md` |
