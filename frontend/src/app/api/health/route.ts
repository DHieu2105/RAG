import { NextResponse } from "next/server";

// Health check endpoint for backend status
export async function GET() {
  const backendBaseUrl = process.env.UNIGUIDE_BACKEND_URL?.trim();

  if (!backendBaseUrl) {
    return NextResponse.json({ status: "offline", reason: "no_backend_url" }, { status: 503 });
  }

  try {
    const url = new URL(backendBaseUrl);
    url.pathname = "/health";
    url.search = "";
    url.hash = "";

    const bypass = url.protocol === "https:" && !url.username && !url.password
      ? process.env.UNIGUIDE_BACKEND_VERCEL_BYPASS_SECRET?.trim() : "";

    const res = await fetch(url.toString(), {
      method: "GET",
      ...(bypass ? { headers: { "x-vercel-protection-bypass": bypass }, redirect: "error" } : {}),
      signal: AbortSignal.timeout(8000),
      cache: "no-store",
    });

    if (res.ok) {
      return NextResponse.json({ status: "online" });
    }
    return NextResponse.json({ status: "offline", code: res.status }, { status: 503 });
  } catch (error) {
    return NextResponse.json({ status: "offline", error: String(error) }, { status: 503 });
  }
}

