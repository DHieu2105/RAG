# UniMate Frontend

Web Next.js độc lập và host asset của UniMate Widget. Web gửi câu hỏi sổ tay đến proxy tại `POST /api/chat`. Proxy chuyển sang FastAPI bằng token server. Cổng sinh viên dùng API Agent và Bearer phiên riêng cho Widget.

## Chạy và kiểm tra

```powershell
npm ci
if (!(Test-Path .env.local)) { Copy-Item .env.example .env.local }
npm run dev
npm run lint
node --test tests/uniguide-widget.test.mjs
npm run build
```

Điền `UNIGUIDE_BACKEND_URL` và `UNIGUIDE_API_TOKEN` bên server. Khi chạy `npm run dev`, có thể dùng Backend HTTP local. Bản production dùng origin HTTPS. Nếu Backend có Vercel Deployment Protection, thêm `UNIGUIDE_BACKEND_VERCEL_BYPASS_SECRET` chỉ ở môi trường server. Xem `GET /api/health` để kiểm tra đường từ Next đến Backend.

## Vercel và Widget

Chọn Root Directory `frontend`, preset Next.js, Node.js 24.x, lệnh cài `npm ci` và lệnh build `npm run build`. Route proxy khai báo `maxDuration = 60` và gọi Backend với deadline 56 giây. Build dùng font Be Vietnam Pro qua `next/font/google`.

Các asset phục vụ từ `public` gồm `/uniguide-widget.js`, `/uniguide-markdown.js`, `/uniguide-widget.css`, `/icons/unimate.svg`. `next.config.ts` cho phép CORS cho hai module JS. Các URL asset được nhúng phải truy cập được từ browser của Portal. [Mã nhúng và API](../EXPERIMENT_README.md) · [Hướng dẫn cấu hình đầy đủ](../README.md)
