import type { Metadata } from "next";
import { Be_Vietnam_Pro } from "next/font/google";
import "./globals.css";

const beVietnamPro = Be_Vietnam_Pro({
  variable: "--font-be-vietnam-pro",
  subsets: ["latin", "vietnamese"],
  weight: ["400", "500", "600", "700"],
});

export const metadata: Metadata = {
  title: "UniMate AI — Trợ lý học vụ",
  applicationName: "UniMate AI",
  description: "Trợ lý học vụ thông minh, hỗ trợ tra cứu sổ tay sinh viên, truy xuất dữ liệu học vụ trực tiếp và tư vấn cá nhân hóa.",
  icons: { icon: { url: "/icons/unimate.svg", type: "image/svg+xml", sizes: "any" } },
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="vi" className={beVietnamPro.variable} suppressHydrationWarning>
      <head>
        <script
          dangerouslySetInnerHTML={{
            __html: `(function(){var saved;try{saved=localStorage.getItem("utc-assistant-theme");}catch(e){}var theme=saved==="dark"||saved==="light"?saved:(window.matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light");document.documentElement.setAttribute("data-theme",theme);})()`,
          }}
        />
      </head>
      <body>{children}</body>
    </html>
  );
}
