import assert from "node:assert/strict";
import test from "node:test";
import { setImmediate } from "node:timers/promises";

// A small DOM stub covers component state and generated nodes without browser automation.
class NodeStub extends EventTarget {
  constructor(tag) {
    super();
    this.tag = tag;
    this.children = [];
    this.attributes = new Map();
    this.textContent = this.value = "";
  }
  setAttribute(name, value) {
    this.attributes.set(name, String(value));
    if (name === "hidden") this.hidden = true;
  }
  getAttribute(name) { return this.attributes.get(name) ?? null; }
  get childElementCount() { return this.children.length; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  focus() {}
  attachShadow() { return (this.shadowRoot = new NodeStub("shadow")); }
  appendNode(tag) {
    const node = new NodeStub(tag);
    this.append(node);
    return node;
  }
  createTHead() { return this.appendNode("thead"); }
  createTBody() { return this.appendNode("tbody"); }
  insertRow() { return this.appendNode("tr"); }
  insertCell() { return this.appendNode("td"); }
}

function descendants(node) {
  return node instanceof NodeStub ? [node, ...node.children.flatMap(descendants)] : [];
}

const registered = new Map();
const storage = new Map();
globalThis.HTMLElement = NodeStub;
globalThis.document = {
  createElement: (tag) => new NodeStub(tag),
  createDocumentFragment: () => new NodeStub("fragment"),
};
globalThis.customElements = { get: (name) => registered.get(name), define: (name, widget) => registered.set(name, widget) };
globalThis.sessionStorage = {
  getItem: (key) => storage.get(key) ?? null,
  setItem: (key, value) => storage.set(key, value),
  removeItem: (key) => storage.delete(key),
};
globalThis.location = new URL("https://portal.example/");
globalThis.window = new EventTarget();

await import("../public/uniguide-widget.js");
const { renderMarkdown } = await import("../public/uniguide-markdown.js");

async function connect(sessionKey) {
  const Widget = registered.get("uniguide-chat");
  const widget = new Widget();
  widget.getAccess = async () => ({ access_token: "short-lived-token", session_key: sessionKey });
  widget.connectedCallback();
  await setImmediate();
  return widget;
}

function get(widget, tag, label) {
  return descendants(widget.shadowRoot).find((node) => node.tag === tag &&
    (!label || [node.getAttribute("aria-label"), node.getAttribute("class")].includes(label)));
}

test("shows UniMate branding when the launcher opens the chat", () => {
  const Widget = registered.get("uniguide-chat");
  const widget = new Widget();
  const launcher = get(widget, "button", "launcher");
  assert.ok(launcher.children.includes("Trợ lý UniMate"));
  assert.equal(get(widget, "strong").textContent, "UniMate AI");
  const logos = descendants(widget.shadowRoot).filter((node) => node.tag === "img");
  assert.equal(logos.length, 2);
  for (const logo of logos) assert.match(logo.getAttribute("src"), /\/icons\/unimate\.svg$/);

  launcher.onclick();
  assert.equal(get(widget, "section", "panel").hidden, false);
  assert.match(get(widget, "p", "message assistant").textContent, /^Xin chào! Mình là UniMate/);
});

test("renders Markdown tables and treats HTML and unsafe links as text", () => {
  const markdown = [
    "### Kết quả", "<img src=x onerror=alert(1)>", "",
    "| Học phần | Điểm |", "| --- | ---: |", "| Cơ sở dữ liệu | **8.9** |", "",
    "[unsafe](javascript:alert) [safe](https://example.test)",
  ].join("\n");
  const nodes = descendants(renderMarkdown(markdown));
  assert.equal(nodes.filter(({ tag }) => tag === "table").length, 1);
  assert.equal(nodes.filter(({ tag }) => tag === "img").length, 0);
  assert.deepEqual(nodes.filter(({ tag }) => tag === "a").map(({ href }) => href), ["https://example.test"]);
  assert.equal(nodes.find(({ tag }) => tag === "strong").textContent, "8.9");
});

test("shows live source provenance without exposing routing details on successful replies", async (t) => {
  storage.clear();
  t.mock.method(globalThis, "fetch", async () => new Response(JSON.stringify({ type: "result", data: {
    answer: "Ngày 08/12/2026 bạn có hai buổi học.", mode: "gemini",
    live_sources: [{ tool: "get_student_schedule", label: "Lịch học", status: "ok",
      retrieved_at: "2026-12-06T03:00:00Z" }],
  } }), { headers: { "Content-Type": "application/x-ndjson" } }));
  const widget = await connect("source-session");
  get(widget, "textarea").value = "Ngày kia tôi học gì?";
  get(widget, "form").onsubmit(new Event("submit"));
  await setImmediate();
  const nodes = descendants(widget.shadowRoot);
  assert.equal(get(widget, "summary").textContent, "Nguồn dữ liệu cổng sinh viên");
  const source = nodes.find(({ tag }) => tag === "li");
  assert.match(source.textContent, /^Lịch học · /);
  assert.match(source.textContent, /6\/12\/(?:20)?26/);
  assert.match(source.textContent, /10:00:00/);
  assert.doesNotMatch(nodes.map(({ textContent }) => textContent).join("\n"),
    /Định tuyến Gemini|Nguồn xử lý tại server|Chế độ offline/);
  widget.disconnectedCallback();
});

test("keeps a useful notice when Gemini falls back after a rate limit", async (t) => {
  storage.clear();
  t.mock.method(globalThis, "fetch", async () => new Response(JSON.stringify({ type: "result", data: {
    answer: "Kết quả từ dữ liệu cổng sinh viên.", mode: "fallback", fallback_reason: "rate_limit",
  } }), { headers: { "Content-Type": "application/x-ndjson" } }));
  const widget = await connect("fallback-session");
  get(widget, "textarea").value = "Hôm nay tôi học gì?";
  get(widget, "form").onsubmit(new Event("submit"));
  await setImmediate();
  assert.ok(descendants(widget.shadowRoot).some(({ textContent }) =>
    textContent === "Gemini đang giới hạn lượt gọi · Đã dùng chế độ dự phòng"));
  widget.disconnectedCallback();
});

test("persists comparison filters across pages and strips student values", async (t) => {
  storage.clear();
  const bodies = [];
  t.mock.method(globalThis, "fetch", async (url, request) => {
    bodies.push(JSON.parse(request.body));
    return new Response(JSON.stringify({ type: "result", data: { answer: "GPA riêng tư 2.75", context: {
      tools: ["get_student_grades"], comparison: { kind: "terms", periods: ["3", "4"], metrics: ["gpa"],
        academic_year: null, gpa: 2.75, courses: ["SECRET-COURSE"] },
    } } }), { headers: { "Content-Type": "application/x-ndjson" } });
  });
  const first = await connect("comparison-session");
  get(first, "textarea").value = "So sánh GPA kỳ 3 và kỳ 4";
  get(first, "form").onsubmit(new Event("submit"));
  await setImmediate();
  assert.doesNotMatch([...storage.values()].join(""), /2\.75|SECRET-COURSE|GPA riêng tư|short-lived-token/);
  first.disconnectedCallback();
  const next = await connect("comparison-session");
  get(next, "textarea").value = "Còn điểm rèn luyện?";
  get(next, "form").onsubmit(new Event("submit"));
  await setImmediate();
  assert.deepEqual(bodies[1].context.comparison, { kind: "terms", periods: ["3", "4"], metrics: ["gpa"], academic_year: null });
  next.disconnectedCallback();
});

test("opens, minimizes, restores context on a new page and clears on close or identity change", async (t) => {
  storage.clear();
  const bodies = [];
  const context = {
    tools: ["get_student_schedule"], handbook_topic: null, schedule_date: "2026-12-02",
    intent: "schedule", term: 3, academic_year: "2026-2027", semester_in_year: 1,
    week_start: "2026-11-30", sources: ["portal"],
  };
  const events = [
    { type: "status", stage: "retrieving" },
    { type: "status", stage: "analyzing" },
    { type: "result", data: {
      answer: "**Thông tin riêng tư**", context: { ...context, grades: [8.9] },
      tables: [{ title: "Lịch học", columns: ["Học phần", "Giờ"], rows: [["Cơ sở dữ liệu", "08:00"]] }],
      sources: [{ article: 12, page_start: 20 }],
    } },
  ];
  t.mock.method(globalThis, "fetch", async (url, request) => {
    assert.equal(url.pathname, "/api/v1/agent/chat/stream");
    assert.equal(request.headers.Authorization, "Bearer short-lived-token");
    bodies.push(JSON.parse(request.body));
    return new Response(events.map((event) => JSON.stringify(event)).join("\n"), {
      headers: { "Content-Type": "application/x-ndjson" },
    });
  });

  const page = await connect("session-a");
  const panel = get(page, "section");
  const launcher = get(page, "button", "launcher");
  assert.equal(panel.hidden, true);
  launcher.onclick();
  assert.equal(panel.hidden, false);
  get(page, "button", "Thu nhỏ").onclick();
  assert.equal(panel.hidden, true);
  launcher.onclick();
  get(page, "textarea").value = "Lịch học ngày mai?";
  get(page, "form").onsubmit(new Event("submit"));
  await setImmediate();
  assert.ok(get(page, "table"));
  assert.equal(get(page, "summary").textContent, "Trích dẫn sổ tay");
  const saved = [...storage.values()][0];
  assert.ok(saved.includes("get_student_schedule"));
  assert.doesNotMatch(saved, /Thông tin riêng tư|Cơ sở dữ liệu|8\.9|short-lived-token|Lịch học ngày mai/);
  page.disconnectedCallback();
  assert.equal(get(page, "table"), undefined);

  const next = await connect("session-a");
  assert.equal(get(next, "section").hidden, false);
  get(next, "textarea").value = "Còn buổi chiều thì sao?";
  get(next, "form").onsubmit(new Event("submit"));
  await setImmediate();
  assert.equal(bodies[1].conversation_id, bodies[0].conversation_id);
  assert.deepEqual(bodies[1].context, context);
  next.disconnectedCallback();

  const other = await connect("session-b");
  assert.equal(storage.size, 0);
  assert.equal(get(other, "section").hidden, true);
  assert.equal(get(other, "table"), undefined);
  get(other, "button", "launcher").onclick();
  get(other, "textarea").value = "Lịch học hôm nay?";
  get(other, "form").onsubmit(new Event("submit"));
  await setImmediate();
  assert.notEqual(bodies[2].conversation_id, bodies[0].conversation_id);
  get(other, "button", "Đóng và xóa cuộc trò chuyện").onclick();
  assert.equal(get(other, "section").hidden, true);
  assert.equal(storage.size, 0);
  assert.equal(get(other, "table"), undefined);
  other.disconnectedCallback();
});

test("retains lookup predicates across navigation without storing record fields", async (t) => {
  storage.clear();
  const bodies = [];
  t.mock.method(globalThis, "fetch", async (_url, request) => {
    bodies.push(JSON.parse(request.body));
    return new Response(JSON.stringify({ type: "result", data: { answer: "private-email@example.edu.vn", context: {
      tools: ["get_announcements"], lookup: {
        tool: "get_announcements", date_from: "2026-12-06", date_to: "2026-12-06",
        filters: [{ field: "category", op: "eq", value: "academic", student_email: "private-email@example.edu.vn" }],
        student_email: "private-email@example.edu.vn", gpa: 3.78, view: "records", history: false,
      },
    } } }), { headers: { "Content-Type": "application/x-ndjson" } });
  });
  const first = await connect("lookup-session");
  get(first, "textarea").value = "Thông báo học vụ ngày 06/12/2026?";
  get(first, "form").onsubmit(new Event("submit"));
  await setImmediate();
  assert.doesNotMatch([...storage.values()].join(""), /private-email|3\.78|short-lived-token/);
  first.disconnectedCallback();
  const next = await connect("lookup-session");
  get(next, "textarea").value = "Còn số lượng?";
  get(next, "form").onsubmit(new Event("submit"));
  await setImmediate();
  assert.deepEqual(bodies[1].context.lookup.filters, [{ field: "category", op: "eq", value: "academic" }]);
  assert.equal(bodies[1].context.lookup.date_from, "2026-12-06");
  assert.equal(bodies[1].context.lookup.requires_repeat, false);
  next.disconnectedCallback();
});
