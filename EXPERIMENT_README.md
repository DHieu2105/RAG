# Tích hợp UniMate vào cổng sinh viên

API Widget dùng phiên riêng của cổng, độc lập với token server–server của UniMate Web. Đường tích hợp đang dùng trong Student Portal Demo là proxy cùng origin. Cổng giữ Bearer của sinh viên ở server và chuyển tiếp NDJSON từ FastAPI về browser.

## Nhúng Widget

Mount đoạn này trong layout sau đăng nhập của cổng. Thay origin ví dụ bằng domain HTTPS của UniMate Frontend. Student Portal Demo phục vụ cùng module qua `/widget/uniguide-widget.js` hoặc chuyển hướng asset đến Frontend nếu có `UNIMATE_FRONTEND_URL`.

```html
<uniguide-chat
  api-url="/api/uniguide/chat"
  auth-url="/api/uniguide/session"
  storage-key="student-portal"
></uniguide-chat>
<script type="module" src="https://unimate-web.example.edu/uniguide-widget.js"></script>
```

Browser tự thêm `/stream` vào `api-url`. Dùng URL gốc `/api/uniguide/chat` như trên. Widget tải `uniguide-markdown.js`, `uniguide-widget.css` và `icons/unimate.svg` theo cùng cây asset. Nếu self-host, lấy đủ bốn tệp từ `RAG-simple/frontend/public` và giữ cấu trúc tương đối. Hai module JS cần CORS khi tải từ origin khác. Next đã đặt `Access-Control-Allow-Origin: *` cho hai module, còn API chat có thiết lập CORS riêng. Nếu cổng dùng CSP, cho phép origin asset ở `script-src`, `style-src` và `img-src`, và origin endpoint chat ở `connect-src` khi gọi khác origin.

Khi đăng xuất hoặc chọn một phiên sinh viên khác, gọi `document.querySelector("uniguide-chat")?.reset()`. Giữ `storage-key` ổn định giữa các trang của cùng website. Widget so sánh `session_key` để bỏ UUID và context của phiên trước. Tên tài khoản và thông tin xác thực ở ngoài context của Widget.

Có thể gán `getPageContext` trước khi mount như `public/app.js` của Portal. Thu thập dữ liệu từ vùng đã được phép và dùng cấu trúc `PageContext` trong OpenAPI. Ví dụ cho trang bảng điểm đã có bộ lọc hợp lệ:

```js
const widget = document.querySelector("uniguide-chat");
widget.getPageContext = () => ({
  page: "grades",
  title: "Bảng điểm",
  term: 3,
  captured_at: new Date().toISOString(),
});
```

Callback là tùy chọn. Ví dụ dùng bộ lọc kỳ 3 để minh họa schema. Backend dùng Portal API khi người dùng đang ở trang khác hoặc khi cần xác minh điểm mới.

## Proxy và phiên sinh viên

| Endpoint trên origin cổng | Contract |
| --- | --- |
| `POST /api/uniguide/session` | Xác minh cookie phiên của cổng. Trả JSON `{"session_key":"opaque-login-session-id"}` chỉ để Widget phân biệt phiên. Sau login mới, ID mới phải khác phiên trước. |
| `POST /api/uniguide/chat/stream` | Xác minh cookie và cấp Bearer đọc ngắn hạn trong backend Portal. Gửi body sang `POST /api/v1/agent/chat/stream` với `Authorization: Bearer <delegated-token>` và `Content-Type: application/json`. Chuyển tiếp status, content type và stream. |
| `POST /api/uniguide/chat` | Cùng quyền và body, chuyển đến endpoint JSON của FastAPI. Hữu ích khi website tự xây giao diện. |

UniMate Web và UniMate Widget dùng chung tiến trình FastAPI và chỉ mục sổ tay. Web dùng `UNIGUIDE_API_TOKEN` của proxy và chạy độc lập với cổng sinh viên. Widget dùng token uỷ quyền riêng của cổng. Chỉ mục hiện tại dùng TF-IDF, BM25 và hợp nhất thứ hạng; reranking không bật mặc định. Repository cũng có công cụ tạo dense embeddings phục vụ xử lý tài liệu offline.

Widget cũng hỗ trợ gọi trực tiếp API khác origin như Python mock trong repository. Điểm cấp quyền phải cùng origin với cổng và trả thêm `access_token` ngắn hạn cùng `session_key`. Ví dụ sẵn có trong `backend/mock_portal/main.py` dùng `/api/uniguide/widget-token`. Khi dùng adapter đăng nhập của website, `widget.getAccess({ signal })` có thể trả cùng JSON. Backend cần allowlist origin cổng bằng `UNIGUIDE_CORS_ORIGINS`. Đường gọi trực tiếp dùng Bearer, còn browser portal auth cùng origin dùng cookie.

## API FastAPI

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
  "question": "GPA hiện tại của tôi bao nhiêu?",
  "conversation_id": "4c4497e4-5800-4b5b-94c5-2845f51700b1",
  "context": null
}
```

Giữ UUID trong cùng hội thoại và gửi lại `context` trả về khi cần. `page_context` là tùy chọn. Agent tự xác minh phiên cho mỗi request. Cấu trúc chính gồm `answer` Markdown, `sources`, `live_sources`, `tables`, `page_source`, `page_tables`, `context`, `processing`, `query_type` và `status`. `query_type` có `knowledge`, `live`, `hybrid` và `page`. `live_sources` ghi trạng thái, công cụ và thời điểm đọc. Coi `processing` là thông tin về planner, generation và fallback, còn kết luận nghiệp vụ nằm ở `answer`.

Stream có thể gửi `{"type":"status","stage":"routing"}`, `retrieving` và `analyzing`, rồi kết thúc bằng `{"type":"result","data":{...}}` hoặc `{"type":"error",...}`. Từ chối yêu cầu đọc hồ sơ khác có thể trả `result` trực tiếp với `status: "forbidden"`. Kiểm tra xác thực và JSON có thể trả lỗi HTTP trước khi stream bắt đầu. Token thiếu hoặc hết hạn trả 401, body sai schema trả 422, Portal không xác minh được phiên trả 503. Các lỗi tài nguyên xảy ra sau khi xác minh có thể xuất hiện trong `live_sources` và `status` của kết quả. Xem `/docs` và `/openapi.json` ở Backend để lấy schema đầy đủ.

## Adapter API học vụ mà cổng cần cung cấp

Backend chỉ gọi base URL do `UNIGUIDE_STUDENT_API_URL` cấu hình, dùng HTTPS ở hosting, thêm Bearer và chặn redirect. Trả JSON UTF-8 với `Cache-Control: no-store`. Mọi request tự xác minh token, thời hạn, scope và người sở hữu phiên. Cổng suy ra sinh viên từ token thay vì nhận mã sinh viên do người hỏi cung cấp.

`GET /v1/session` trả ví dụ:

```json
{"active":true,"scopes":["grades:read","schedule:read","exams:read","curriculum:read","graduation:read"]}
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

Trong `grades.courses[]`, gửi `code`, `course`, `credits`, `score` hệ 10 và `passed`. Các trường `term_number`, `grade_point`, `letter`, `included_in_gpa`, `attempt_type` (first, retake, improvement) hỗ trợ truy vấn phân tích. Gửi đầy đủ các lần học đã có điểm để xếp hạng mức thay đổi đúng. Trong `semesters[]`, gửi `number`, `label`, `gpa`, `earned_credits`, GPA tích lũy `cumulative_gpa` nếu có và `courses[]`. Điểm thành phần là `components.attendance`, `midterm`, `final`. Để null khi chưa công bố.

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
# Từ backend, trong một terminal riêng
$env:UNIGUIDE_MOCK_ADMIN_KEY = 'demo-local-edit'
python -m uvicorn mock_portal.main:app --host 127.0.0.1 --port 8100
```

Trỏ `UNIGUIDE_STUDENT_API_URL` của Backend đến `http://127.0.0.1:8100` và cho phép origin mock nếu gọi FastAPI trực tiếp. Mock Python không ký fixture cho Gemini. Với Student Portal Demo, luồng gửi fixture cần khóa ngẫu nhiên dùng chung chỉ trong môi trường hai tiến trình và xác minh chữ ký từng tài nguyên trên loopback. Xem [cờ và cấu hình triển khai](README.md#vercel).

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
