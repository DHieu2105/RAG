# UniMate AI

Trợ lý học vụ dùng chung một API FastAPI cho UniMate Web và UniMate Widget.

## Kiến trúc

| Thành phần | Vai trò |
| --- | --- |
| UniMate Web | Giao diện Next.js độc lập. Browser gọi `POST /api/chat`. Proxy Next chuyển đến `POST /api/v1/chat` bằng `UNIGUIDE_API_TOKEN`. Web dùng sổ tay K67 và có thể chạy khi cổng sinh viên tắt. |
| UniMate Widget | Web Component `<uniguide-chat>` trên cổng sinh viên. Cổng xác minh cookie, cấp Bearer ngắn hạn cho backend và giữ token ở server khi dùng proxy cùng origin. |
| Knowledge RAG | Dùng index TF-IDF có sẵn trong `backend/data/processed/tfidf_index.json`. Chế độ `hybrid` bổ sung BM25, hợp nhất thứ hạng và reranking, với trích dẫn phần, điều, khoản và trang K67. |
| Dynamic Web Retrieval | FastAPI xác minh phiên với `GET /v1/session` và đọc tài nguyên `GET /v1/me/*` từ URL Portal đã cấu hình. Widget có thể hỏi lịch thi khi đang ở trang chủ vì backend gọi API tương ứng. DOM chỉ bổ sung mốc và nội dung trang trong phạm vi cho phép. |
| Academic Reasoning Engine | Tính GPA theo mốc, chênh lệch và thứ hạng, nhóm môn theo metadata, tín chỉ và dự báo theo giả định đã kiểm tra. |
| Gemini Agentic RAG | Khi bật Agentic, mô hình nhận câu hỏi đã lọc và context đã định kiểu, đề xuất công cụ, đọc chứng cứ và có thể yêu cầu bổ sung trước khi viết câu trả lời. Backend xác minh quyền, số liệu và nguồn. |
| Fast Path và Fallback | Tra cứu vô hướng và các dữ liệu ngoài phạm vi gửi có đường local. Khi provider lỗi, vượt ngân sách hoặc bản trả lời không qua kiểm định, hệ thống dùng luồng local với nguồn kiểm chứng được. |

Dữ liệu học vụ được đọc theo từng lượt từ tài khoản hiện tại và nằm ngoài chỉ mục sổ tay. Browser Web có thể lưu lịch sử trong trình duyệt. Widget giữ tin nhắn và bảng trong bộ nhớ của trang, với ngữ cảnh giới hạn theo phiên. Xem [contract và mã nhúng Widget](EXPERIMENT_README.md).

## Chạy local

Yêu cầu Python 3.12 và Node.js 24 LTS. Portal Node yêu cầu Node.js từ 22. Chạy từ root của từng project tương ứng. Tạo file cấu hình từ mẫu khi chưa có và đặt cùng một giá trị `UNIGUIDE_API_TOKEN` ở Backend và Frontend.

**Terminal 1 · Backend**

```powershell
cd RAG-simple/backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
# Chạy cùng Student Portal Demo. Bỏ dòng này và để trống URL khi chỉ dùng Web.
$env:UNIGUIDE_STUDENT_API_URL = 'http://127.0.0.1:8200'
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 · UniMate Web**

```powershell
cd RAG-simple/frontend
npm ci
if (!(Test-Path .env.local)) { Copy-Item .env.example .env.local }
npm run dev
```

**Terminal 3 · Student Portal Demo**

```powershell
cd Student-Portal-Demo
if (!(Test-Path .env)) { Copy-Item .env.example .env }
npm start
```

Mở [Web](http://127.0.0.1:3000), [Portal + Widget](http://127.0.0.1:8200), [health Backend](http://127.0.0.1:8000/health) và [OpenAPI](http://127.0.0.1:8000/openapi.json). Index đi kèm đủ để chạy bố trí này. Đặt `GEMINI_API_KEY` ở Backend để thử các đường gọi Gemini được phép. Giữ trống key để thử đường local.

### Demo Gemini và rollback

Đường Gemini với dữ liệu học vụ chỉ dành cho fixture gốc đã ký của Student Portal Demo. Cả hai tiến trình phải có cùng `UNIGUIDE_FIXTURE_SIGNING_KEY` ngẫu nhiên dài 64 ký tự hex trong môi trường tiến trình. Backend phải gọi Portal qua đúng `http://127.0.0.1:<port>`. Đặt `UNIGUIDE_AGENT_MODEL_ENABLED=1`, `UNIGUIDE_AGENTIC_ENABLED=1`, `UNIGUIDE_AGENT_HANDBOOK_ONLINE=1` và `UNIGUIDE_AGENT_LIVE_SYNTHESIS=1` trên Backend cho lượt thử này. Workspace đã sửa sẽ mất xác minh fixture và được xử lý local.

Ví dụ tạo khóa dùng chung trong shell khởi chạy Backend và Portal dưới dạng tiến trình con:

```powershell
$fixtureKeyBytes = [byte[]]::new(32)
$fixtureRandom = [System.Security.Cryptography.RandomNumberGenerator]::Create()
try { $fixtureRandom.GetBytes($fixtureKeyBytes) } finally { $fixtureRandom.Dispose() }
$env:UNIGUIDE_FIXTURE_SIGNING_KEY = ([BitConverter]::ToString($fixtureKeyBytes) -replace '-').ToLowerInvariant()
```

Khởi tạo lại khóa mỗi lần chạy demo và bỏ biến này khỏi shell cha sau khi hai tiến trình đã nhận giá trị.

Chuyển `UNIGUIDE_AGENTIC_ENABLED=0` rồi khởi động lại Backend để chọn đường điều phối cũ. Đặt `UNIGUIDE_AGENT_LIVE_SYNTHESIS=0` hoặc bỏ signing key để tắt việc gửi fixture. Với Web độc lập, các đường tổng hợp sổ tay có thể gọi Gemini nếu có key. `UNIGUIDE_AGENT_HANDBOOK_ONLINE` là cờ cho tổng hợp sổ tay của Widget cũ và Agentic Web. Catalog Agentic Widget có công cụ sổ tay công khai khi đường agent được bật.

## Vercel

Tạo ba Vercel Projects từ hai repository. Cấu hình Preview và Production độc lập.

| Project | Root Directory | Build và runtime |
| --- | --- | --- |
| UniMate Frontend | `frontend` trong repo UniMate | Preset Next.js, Node.js 24.x, `npm ci`, `npm run build`. Cấu hình header của module Widget nằm trong `next.config.ts`. |
| UniMate Backend | `backend` trong repo UniMate | Preset Other, Python 3.12, `requirements.txt`, entrypoint ASGI `api/index.py` và `vercel.json`. Giữ index bên trong root này. Để Vercel xử lý build mặc định. |
| Student Portal Demo | `.` trong repo Portal | Preset Other, Node.js 24.x, `api/index.mjs`, `vercel.json` gom `public/**`. Các dependency production đều là API tích hợp của Node. Giữ build mặc định theo hướng dẫn Portal. |

[Root Directory](https://vercel.com/docs/monorepos) · [Python runtime](https://vercel.com/docs/functions/runtimes/python) · [Node.js versions](https://vercel.com/docs/functions/runtimes/node-js/node-js-versions)

**Frontend**

- `UNIGUIDE_BACKEND_URL` là origin HTTPS của Backend. `UNIGUIDE_API_TOKEN` là cùng secret phía server đã cấu hình trên Backend.
- `UNIGUIDE_BACKEND_VERCEL_BYPASS_SECRET` chỉ dùng khi Backend có Deployment Protection. Tệp JS, CSS và SVG Widget trên Frontend cần truy cập được trong trình duyệt.

**Backend**

- `UNIGUIDE_STUDENT_API_URL` là HTTPS base URL triển khai `/v1/session` và `/v1/me/*`. Để trống nếu chỉ dùng Web. `UNIGUIDE_STUDENT_API_TIMEOUT` mặc định 4 giây. `UNIGUIDE_STUDENT_API_VERCEL_BYPASS_SECRET` là tùy chọn nếu cần qua Deployment Protection của Portal.
- `UNIGUIDE_CORS_ORIGINS` liệt kê chính xác các origin HTTPS nếu trình duyệt gọi API trực tiếp. Gọi giữa hai server proxy không cần CORS. Giữ `UNIGUIDE_RETRIEVAL_MODE=hybrid`, đường index mặc định và `RAG_DEBUG=0`.
- Giữ `UNIGUIDE_AGENT_LIVE_SYNTHESIS=0` và để signing key unset trên Vercel và Portal thật. Các cờ Agentic và Gemini dùng cho đường sổ tay công khai có thể bật sau khi kiểm tra Preview. Dữ liệu thật tiếp tục được xử lý local tại Backend.

**Portal**

- Đặt `PORTAL_ORIGIN`, `UNIMATE_FRONTEND_URL` và `RAG_API_URL` bằng URL HTTPS. `RAG_API_URL` kết thúc ở `/api/v1/agent/chat`. `RAG_VERCEL_BYPASS_SECRET` là tùy chọn cho proxy Portal.
- Dùng `UPSTASH_REDIS_REST_URL` và `UPSTASH_REDIS_REST_TOKEN` để workspace, phiên và token dùng được qua nhiều invocation. Có thể tách namespace bằng `PORTAL_REDIS_PREFIX`. `PORTAL_DEVELOPER_KEY` dành cho Developer Panel của demo.

Chat Next, function Backend và function Portal đặt trần 60 giây. Proxy Next và Portal có deadline 56 giây, Backend cấp 52 giây mỗi lượt. Vòng Agentic tối đa 37 giây, 4 lời gọi model và 10 lần thực thi công cụ. Widget nhận `application/x-ndjson` trực tiếp từ proxy Portal. Backend nạp index theo nhu cầu và lưu trong tiến trình ấm. Portal Vercel dùng Redis cho trạng thái qua cold start và xác thực trong từng tài nguyên. [Thời lượng function](https://vercel.com/docs/functions/configuring-functions/duration) · [Streaming trên Vercel](https://vercel.com/docs/functions/streaming-functions)

Kiểm tra Preview với ba domain thật, bao gồm Web khi Portal chưa kết nối, CORS cho module Widget, xác thực phiên, stream nhiều dòng và reload sang invocation khác. Nếu dùng Deployment Protection, xác minh từng đường gọi server–server. Xem riêng [tài liệu tích hợp Portal thật](EXPERIMENT_README.md).

## Kiểm tra kỹ thuật và chất lượng

```powershell
# Backend
python -m pip install -r requirements-dev.txt
python -m pytest -q

# Frontend
npm ci
npm run lint
node --test tests/uniguide-widget.test.mjs
npm run build
```

Đánh giá Agentic gần nhất có 5/10 lượt held-out trả đủ nội dung chính, so với 3/10 của đối chứng local. Tập thực tế trong vòng đo đầy đủ đạt 6/10, so với 8/10 ở luồng cũ. Độ trễ p50 là 6,46 giây so với 1,65 giây. Provider từng trả HTTP 429 và một số trường hợp xếp hạng, đối chiếu GPA lịch sử còn thiếu. Test kỹ thuật kiểm tra đường chạy và phân quyền. Các số liệu trả lời AI cần được đọc cùng các tình huống và fallback trong báo cáo thử nghiệm.
