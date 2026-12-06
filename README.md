# UniMate AI

Trợ lý học vụ dùng chung một API FastAPI cho UniMate Web và UniMate Widget.

## Kiến trúc

Trợ lý học vụ thông minh, hỗ trợ tra cứu sổ tay sinh viên, truy xuất dữ liệu học vụ trực tiếp và tư vấn cá nhân hóa.

UniMate AI sử dụng kiến trúc **RAG (Retrieval-Augmented Generation)** với tìm kiếm **TF-IDF + BM25**, hợp nhất thứ hạng và tổng hợp qua **Google Gemini API**. Công cụ dense embedding phục vụ xử lý offline được giữ riêng; query expansion và reranking không bật mặc định trong luồng production.

Hệ thống hỗ trợ tra cứu quy chế đào tạo tín chỉ, học bổng, điểm rèn luyện, chuẩn đầu ra... có trích dẫn (Điều, Khoản, số trang). Khi thay sổ tay hoặc trường, cần kiểm tra lại metadata, bảng quy đổi điểm và các quy tắc đối chiếu với bộ câu hỏi nghiệm thu.

## UniMate Web và UniMate Widget

| Hình thức | Cách sử dụng | Nguồn trả lời |
| --- | --- | --- |
| **UniMate Web** | Mở giao diện Next.js độc lập ở `http://localhost:3000`. Lịch sử hội thoại lưu trong trình duyệt. | Sổ tay sinh viên và trích dẫn. Chạy với Next.js và FastAPI, kể cả khi cổng sinh viên tắt. |
| **UniMate Widget** | Nhúng widget vào cổng sinh viên đã tích hợp xác thực. Có thể thử bằng mock portal trong repo. | Sổ tay, ngữ cảnh từ các vùng DOM được cổng cho phép và dữ liệu học vụ truy xuất qua API theo quyền của phiên. |

Cả hai dùng cùng tiến trình FastAPI, pipeline truy xuất và chỉ mục sổ tay. UniMate Web gọi `/api/chat` trên Next.js, rồi proxy chuyển tới `/api/v1/chat`. Token giữa Next.js và FastAPI chỉ cấp quyền gọi API sổ tay. Khi cần dữ liệu cá nhân, UniMate Widget gọi `/api/uniguide/chat/stream` trên cổng để chuyển tiếp tới `/api/v1/agent/chat/stream` bằng token do phiên sinh viên cấp.

Khi tích hợp Widget, đặt `UNIGUIDE_STUDENT_API_URL` trỏ đến API học vụ của cổng và cấu hình proxy của cổng trỏ đến FastAPI. Cổng cấp quyền đọc theo từng phiên. Xem [hướng dẫn tích hợp](EXPERIMENT_README.md). Student Portal Demo có repository và Vercel Project riêng, ở ngoài repository UniMate.

---

Widget hỗ trợ đối chiếu GPA, điểm rèn luyện và học phí theo các học kỳ được chỉ định, GPA theo năm đào tạo, và mô phỏng tác động học lại/cải thiện đến GPA tích lũy. Ví dụ: “So sánh GPA, điểm rèn luyện và học phí kỳ 3 và kỳ 4”, “Nếu cải thiện EN101 lên 8 thì GPA bao nhiêu?”. Phép tính chạy bằng mã từ bảng điểm đã kiểm tra và bảng quy đổi truy xuất trong sổ tay; điểm xuất phát sai, thiếu tín chỉ hoặc thiếu quy định sẽ được báo rõ. So sánh học bổng Giỏi/Xuất sắc hiển thị bảng tiêu chí và điều kiện xét chung có nguồn trên cả Web và Widget.

## 📋 Yêu Cầu Cần Chuẩn Bị

Cài đặt sẵn trên máy tính:

1. **Python 3.12+**
2. **Node.js 20.9 trở lên** và **npm**
3. **Google Gemini API Key** (tạo miễn phí tại [Google AI Studio](https://aistudio.google.com/))

---

## 🚀 Hướng Dẫn Cài Đặt & Chạy Local Từ A Đến Z

### Bước 1: Clone repo về máy

```bash
git clone <URL_REPO>
cd RAG-simple
```

---

### Bước 2: Lấy Google Gemini API Key

1. Truy cập [Google AI Studio](https://aistudio.google.com/) và tạo một API Key (hoàn toàn miễn phí).
2. Lưu lại API key này để điền vào cấu hình `.env` ở Bước 4.

---

### Bước 3: Đặt tài liệu Sổ tay & Logo trường

1. Đặt file PDF sổ tay sinh viên vào thư mục `data/raw/` (hệ thống sẽ tự động quét và nhận file `.pdf` bất kỳ).
2. *(Tùy chọn)* Đặt file logo trường vào `frontend/public/logo.png`.

---

### Bước 4: Thiết lập Backend

1. Mở terminal tại thư mục `backend`:

   ```bash
   cd backend
   ```
2. Tạo và kích hoạt môi trường ảo:

   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python -m venv .venv
     source .venv/bin/activate
     ```
3. Cài đặt các thư viện cần thiết:

   ```bash
   pip install -r requirements.txt
   ```
4. Tạo file cấu hình `backend/.env`:

   - Copy từ file `.env.example`:
     - Windows: `copy .env.example .env`
     - macOS/Linux: `cp .env.example .env`
   - File `backend/.env` chạy local cơ bản:
     ```dotenv
     UNIGUIDE_API_TOKEN=replace-with-the-same-local-token
     UNIGUIDE_CORS_ORIGINS=http://localhost:3000
     UNIGUIDE_RETRIEVAL_MODE=hybrid
     GEMINI_API_KEY=your-gemini-api-key-here
     GEMINI_MODEL=gemini-3.5-flash-lite
     ```

---

### Bước 5: Xử lý dữ liệu sổ tay khi dùng PDF khác

Repo đã có chỉ mục TF-IDF cho sổ tay hiện tại. Có thể bỏ qua bước này khi dùng bộ dữ liệu đi kèm. Cài `pip install -r requirements-dev.txt` trước khi chạy các lệnh xử lý PDF hoặc tạo embedding.

Đảm bảo terminal đang ở thư mục `backend` và đã kích hoạt môi trường ảo (`.venv`):

1. **Cắt đoạn văn bản (Preprocessing):**

   ```bash
   python -m app.rag.preprocessing
   ```
2. **Tạo Vector Embeddings (mô hình BAAI/bge-m3):**

   ```bash
   python -m app.rag.embeddings
   ```

Backend đọc chỉ mục TF-IDF đã lưu và tạo BM25 trong bộ nhớ khi cần. Backend production cần giữ tệp `backend/data/processed/tfidf_index.json`.

---

### Bước 6: Thiết lập Frontend

1. Mở một cửa sổ terminal mới và vào thư mục `frontend`:

   ```bash
   cd frontend
   npm ci
   ```
2. Tạo file cấu hình `frontend/.env.local`:

   - Tạo file `frontend/.env.local` với nội dung:
     ```dotenv
     UNIGUIDE_BACKEND_URL=http://localhost:8000
     UNIGUIDE_API_TOKEN=replace-with-the-same-local-token
     ```

   *(Lưu ý: `UNIGUIDE_API_TOKEN` phải giống nhau ở cả `backend/.env` và `frontend/.env.local`)*.

---

## 🏃 Chạy Ứng Dụng

### Chạy UniMate Web độc lập

Mở **2 terminal** song song:

- **Terminal 1 — Backend (FastAPI):**

  ```bash
  cd backend
  # Đảm bảo đã activate .venv
  uvicorn app.main:app --reload
  ```

  Backend chạy tại: `http://localhost:8000` (Tài liệu API: `http://localhost:8000/docs`).
- **Terminal 2 — Frontend (Next.js):**

  ```bash
  cd frontend
  npm run dev
  ```

  Mở trình duyệt truy cập: **`http://localhost:3000`**.

---

### Cách 2: Chạy trực tiếp trên Terminal (CLI Test)

Nếu chỉ muốn test nhanh câu trả lời của AI và thuật toán tìm kiếm RAG mà không cần bật web:

```bash
cd backend
python run_rag_local.py
```

Nhập câu hỏi trực tiếp trên terminal (gõ `exit` để thoát).

---

## Triển khai trên Vercel

Dùng hai Vercel Projects hiện có cho UniMate. Tạo Project thứ ba từ repository riêng của Student Portal Demo. Frontend cung cấp Web độc lập và tài nguyên Widget. Backend sở hữu API chat, Agent và chỉ mục. Portal sở hữu hồ sơ demo, phiên và dữ liệu học vụ. Redis của Portal được kết nối qua Vercel Marketplace khi cần triển khai trạng thái dùng chung.

### UniMate Frontend

Dùng Root Directory `frontend`, preset Next.js, Node.js 24.x, lệnh cài `npm ci` và lệnh build `npm run build`. Next.js phục vụ Web và các asset `/uniguide-widget.js`, `/uniguide-widget.css`, `/uniguide-markdown.js` và `/icons/`. Route `/api/chat` là proxy phía server, function tối đa 60 giây và fetch tối đa 56 giây. `npm start` yêu cầu URL HTTPS của FastAPI có chứng chỉ Node tin cậy. Khi chạy `npm run dev` có thể dùng HTTP loopback.

| Biến Frontend | Giá trị |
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

| Biến Backend | Giá trị |
| --- | --- |
| `UNIGUIDE_API_TOKEN` | Cùng secret với frontend, dành cho API sổ tay Web. |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | Key phía backend và model được cấp quyền. Model mặc định là `gemini-3.5-flash-lite`. |
| `UNIGUIDE_CORS_ORIGINS` | Danh sách origin HTTPS phân tách bằng dấu phẩy nếu trình duyệt gọi FastAPI trực tiếp. Hai proxy cùng origin không dùng CORS để gọi FastAPI. |
| `UNIGUIDE_RETRIEVAL_MODE`, `UNIGUIDE_INDEX_PATH` | Giữ mặc định `hybrid` và bỏ trống đường dẫn để dùng index đi kèm. |
| `UNIGUIDE_STUDENT_API_URL`, `UNIGUIDE_STUDENT_API_TIMEOUT` | Origin HTTPS của Portal có `/v1/session` và `/v1/me/*`. Bỏ URL trống nếu chỉ dùng Web. Timeout mặc định 4 giây, tối đa 8 giây được dùng cho mỗi lời gọi trong lượt chat. |
| `UNIGUIDE_STUDENT_API_VERCEL_BYPASS_SECRET` | Tùy chọn. Automation Bypass secret của Student Portal nếu API Portal được Vercel bảo vệ. |
| `UNIGUIDE_AGENT_MODEL_ENABLED`, `UNIGUIDE_AGENT_HANDBOOK_ONLINE` | Mặc định `0`. Bật riêng để định tuyến Gemini hoặc tổng hợp đoạn sổ tay. Web vẫn dùng Gemini cho câu cần sinh câu trả lời. |
| `UNIGUIDE_AGENT_LIVE_SYNTHESIS` | Biến cũ, không còn bật tổng hợp tự do dữ liệu cá nhân. Nhận định học vụ dùng dữ kiện đã kiểm tra và mẫu có giới hạn kết luận. |

Web và Agent dùng chung ngân sách xử lý 52 giây tính từ khi request vào ứng dụng, chừa 8 giây cho overhead của Vercel. Session và các tool đọc học vụ dùng tối đa 8 giây mỗi chặng, các tool chạy song song. Gemini Function Calling có tối đa 8 giây. Tổng hợp sổ tay của Widget chia sẻ 14 giây với retrieval, kể cả lượt tra cứu bổ sung. Một lần gọi sinh câu trả lời của Gemini dùng tối đa 16 giây trong ngân sách còn lại, gồm tối đa một lần thử lại nếu lỗi tạm thời và còn đủ thời gian. HTTP 429 đi thẳng vào luồng xử lý lỗi hoặc fallback hiện có.

### Student Portal Demo và thứ tự phát hành

1. Review và commit các file UniMate đã chọn. Từ repo UniMate, chạy `git push -u origin experiment/agentic-rag` để gửi nhánh review. Bản Preview và bản Production dùng env riêng. Production theo quy trình duyệt và phát hành của nhóm.
2. Sau khi bản UniMate được duyệt, cập nhật UniMate Backend và Frontend trên hai project hiện có. Xác minh `GET /health` trên FastAPI và `GET /api/health` trên Next.js. Mở Web hỏi một câu sổ tay có trích dẫn. Giữ `UNIGUIDE_STUDENT_API_URL` trống nếu Portal chưa sẵn sàng.
3. Tạo repository riêng và push Student Portal từ thư mục Portal. Import repository trên Vercel với **Other**, Root Directory `.`, Node.js 24.x và không thêm lệnh build tùy chỉnh. Kết nối Upstash Redis sau khi kiểm tra gói và chi phí. Đặt `PORTAL_ORIGIN`, `UNIMATE_FRONTEND_URL`, `RAG_API_URL` đến `/api/v1/agent/chat`, biến Redis và mã Developer Panel theo README trong repository Portal. Dùng URL HTTPS thực tế từ các project.
4. Deploy Portal, kiểm tra `/api/health` rồi cập nhật `UNIGUIDE_STUDENT_API_URL` và redeploy UniMate Backend. Trên Portal kiểm tra widget tải từ frontend, stream trả dòng trạng thái trước kết quả, DOM context và dữ liệu đúng phiên. Thử chỉnh điểm rồi hỏi lại. Chạy ở cửa sổ riêng tư để kiểm tra cách ly dữ liệu.
5. Kiểm tra Deployment Protection nếu proxy nhận redirect, HTML hay `401/403` của Vercel. Cấu hình Automation Bypass phía server của từng cặp caller và project đích, hoặc dùng domain production có quyền truy cập phù hợp. Portal dùng `RAG_VERCEL_BYPASS_SECRET` cho backend. Tài nguyên Widget dùng bởi trình duyệt cần truy cập được từ miền frontend mà không nhúng bypass secret.

Portal có bộ đếm riêng để giới hạn chi phí chat. Nếu mở UniMate Web công khai, cấu hình giới hạn tại Vercel cho `POST /api/chat` phù hợp với quota Gemini của project.

---

## 🔄 Cách Đổi Sổ Tay Của Trường Khác

Giao diện đã được thiết kế sẵn dạng tổng quát. Khi muốn đổi sổ tay trường khác:

1. Đặt file PDF sổ tay mới vào `data/raw/` (xóa file cũ).
2. *(Tùy chọn)* Thay logo mới tại `frontend/public/logo.png`.
3. Xóa các file trong `data/processed/` (nếu có).
4. Chạy lại 2 lệnh xử lý:
   ```bash
   cd backend
   python -m app.rag.preprocessing
   python -m app.rag.embeddings
   ```
5. Khởi động lại backend là xong!

---

## 🧪 Kiểm Thử (Testing)

Bộ hồi quy `backend/tests/test_answer_reliability.py` kiểm tra câu hỏi ngoài tài liệu, câu nhiều chủ đề, phân biệt “tối thiểu” với đại từ “tôi”, câu hỏi xét điều kiện cá nhân, môn còn nợ sau học lại và lỗi nguồn sổ tay. Phản hồi do mô hình sinh chỉ được trả khi từng ý có nguồn hỗ trợ; kiểm tra bao gồm phần, điều, khoản, trang, các con số, đơn vị và ngưỡng so sánh. Khi phần diễn giải không xác minh được hoặc mô hình không khả dụng, Web và Widget có thể trả trích đoạn gốc liên quan có nguồn. Nếu không có căn cứ liên quan, hệ thống thông báo thiếu thông tin. Trạng thái nội bộ `extractive` phân biệt trích đoạn với câu trả lời tổng hợp và không mặc nhiên tính là trả lời đầy đủ trong đánh giá.

Các phép kiểm tra này là rào chắn theo cấu trúc và từ vựng, chưa phải chứng minh ngữ nghĩa hay đánh giá chất lượng độc lập. Cần đánh giá thêm bằng câu hỏi thực tế và đầu ra Gemini trước khi sử dụng cho quyết định học vụ. GPA, chuẩn đầu ra và thông tin xét duyệt vẫn cần API có thẩm quyền; hệ thống không tự cấp học bổng hoặc công nhận tốt nghiệp.

Chạy bộ unit test tự động để kiểm tra toàn bộ pipeline:

```bash
cd backend
pip install -r requirements-dev.txt
python -m pytest -q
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
