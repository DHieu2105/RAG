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

Chi tiết triển khai nằm trong `Student-Portal-Demo/portal.mjs` ở hàm `chat` và các nhánh route tương ứng. Proxy của demo chuyển stream bằng pipeline trên Node, gửi `Cache-Control: no-store` và `X-Accel-Buffering: no` cho NDJSON. Bearer của demo sống 75 giây, tham chiếu tới phiên server, với workspace và người dùng được xác định từ phiên. Cổng thật cần cấp token có hạn dùng, phân quyền, thu hồi khi đổi phiên và kiểm tra origin/CSRF theo cơ chế đăng nhập của cổng. Giữ token server–server, cookie, header bypass và nội dung chat ra khỏi log chia sẻ.

Widget cũng hỗ trợ gọi trực tiếp API khác origin như Python mock trong repository. Điểm cấp quyền phải cùng origin với cổng và trả thêm `access_token` ngắn hạn cùng `session_key`. Ví dụ sẵn có trong `backend/mock_portal/main.py` dùng `/api/uniguide/widget-token`. Khi dùng adapter đăng nhập của website, `widget.getAccess({ signal })` có thể trả cùng JSON. Backend cần allowlist origin cổng bằng `UNIGUIDE_CORS_ORIGINS`. Đường gọi trực tiếp dùng Bearer, còn browser portal auth cùng origin dùng cookie.

## API FastAPI

| Route | Đầu vào và xác thực |
| --- | --- |
| `GET /health`, `GET /api/health` | Health Backend. Frontend có `GET /api/health` riêng để kiểm tra đường gọi Backend. |
| `POST /api/v1/chat` | Token server của Web. JSON `{"question":"...","history":[]}`, với các message có `role` và `content`. |
| `POST /api/v1/agent/chat` | Bearer cấp bởi cổng. JSON ở mẫu bên dưới. |
| `POST /api/v1/agent/chat/stream` | Cùng body và quyền, trả `application/x-ndjson`. |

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

| GET sau `/v1/me/` | Scope | Trường chính được Backend đọc |
| --- | --- | --- |
| `profile` | `profile:read` | `display_name`, `program`, `cohort`. Có thể thêm `year`, `academic_year`, `current_term`, `semester_in_year`, `status`. |
| `grades` | `grades:read` | `gpa` hệ 4 hoặc null, `earned_credits`, `current_term`, `gpa_credits`, `gpa_weighted_points`, `courses[]`, `semesters[]`. |
| `schedule`, `exams` | `schedule:read`, `exams:read` | `entries[]` với `date`, `start`, `end`, `code`, `course`, `room`. Dùng ISO và giờ học vụ Việt Nam. |
| `tuition` | `tuition:read` | `term`, `balance_vnd`. |
| `training` | `training:read` | `term`, `score` hệ 100, `term_number`, `history[]` với điểm và kỳ nếu có. |
| `curriculum` | `curriculum:read` | `program`, `required_credits`, `current_term`, `courses[]`. |
| `graduation` | `graduation:read` | `earned_credits`, `required_credits`, `requirements[]`, `standard_terms`, `overdue_required[]`, `official_gpa`. Có thể thêm `assessment` đang được cổng xác minh. |
| `announcements` | `announcements:read` | `titles[]`. |

Trong `grades.courses[]`, gửi `code`, `course`, `credits`, `score` hệ 10 và `passed`. Các trường `term_number`, `grade_point`, `letter`, `included_in_gpa`, `attempt_type` (first, retake, improvement) hỗ trợ truy vấn phân tích. Gửi đầy đủ các lần học đã có điểm để xếp hạng mức thay đổi đúng. Trong `semesters[]`, gửi `number`, `label`, `gpa`, `earned_credits`, GPA tích lũy `cumulative_gpa` nếu có và `courses[]`. Điểm thành phần là `components.attendance`, `midterm`, `final`. Để null khi chưa công bố.

Trong `curriculum.courses[]`, gửi `code`, `course`, `term_number`, `credits`. Các trường tùy chọn gồm `planned_term`, `prerequisites`, `unmet_prerequisites`, `progress`, `kind` và `classification`. Engine dùng dữ liệu phân loại đã có như `required/elective` hoặc `general/specialization`. Khi Portal thiếu metadata, câu trả lời cần nêu giới hạn.

Có thể trả 401 cho token sai hoặc hết hạn, 403 cho scope thiếu và 404/204 hoặc `{}` cho dữ liệu chưa có. `entries: []` biểu thị lịch hợp lệ đang trống. Các trường bổ sung được bỏ qua ở adapter. Các cấu trúc chính nằm trong `backend/app/agent/live_data.py`.

## Local, Preview và Portal thật

Theo [README chính](README.md) để chạy ba tiến trình. Mẫu HTML Python chỉ để smoke test local và phục vụ trên loopback:

```powershell
# Từ backend, trong một terminal riêng
$env:UNIGUIDE_MOCK_ADMIN_KEY = 'demo-local-edit'
python -m uvicorn mock_portal.main:app --host 127.0.0.1 --port 8100
```

Trỏ `UNIGUIDE_STUDENT_API_URL` của Backend đến `http://127.0.0.1:8100` và cho phép origin mock nếu gọi FastAPI trực tiếp. Mock Python không ký fixture cho Gemini. Với Student Portal Demo, luồng gửi fixture cần khóa ngẫu nhiên dùng chung chỉ trong môi trường hai tiến trình và xác minh chữ ký từng tài nguyên trên loopback. Xem [cờ và cấu hình triển khai](README.md#vercel).

Đối với Portal thật, giữ `UNIGUIDE_AGENT_LIVE_SYNTHESIS=0` và signing key unset. Trước khi tích hợp, team cổng cần ánh xạ các schema trên, cho phép tài nguyên theo scope thực tế, kiểm tra hết hạn/thu hồi token, cách ly workspace và kiểm tra Preview bằng HTTPS. Dùng fixture demo khi thử công cụ Gemini có gửi dữ liệu học vụ. Chỉ mục chỉ chứa tài liệu sổ tay.
