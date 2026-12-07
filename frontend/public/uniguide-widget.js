import { renderMarkdown, renderTable } from "./uniguide-markdown.js";

const LOGO_URL = new URL("./icons/unimate.svg", import.meta.url);
const GREETING = "Xin chào! Mình là UniMate — trợ lý AI đồng hành cùng bạn trong hành trình đại học. Mình có thể giúp bạn tra cứu sổ tay sinh viên, tìm hiểu quy chế, xem thông tin học vụ và đưa ra những tư vấn phù hợp với tình trạng học tập của bạn.";

const STAGES = {
  routing: "Đang xác định dữ liệu cần dùng…",
  retrieving: "Đang truy xuất dữ liệu…",
  analyzing: "Đang phân tích…",
};
const SOURCE_DATE = new Intl.DateTimeFormat("vi-VN", {
  dateStyle: "short", timeStyle: "medium", timeZone: "Asia/Ho_Chi_Minh",
});
const CONTEXT_TOOLS = new Set([
  "get_student_profile", "get_student_grades", "get_student_schedule", "get_exam_schedule",
  "get_tuition", "get_training_score", "get_curriculum", "get_graduation_status", "get_announcements",
  "get_student_awards", "get_student_warnings", "get_student_decisions", "get_student_certificates", "get_student_registration",
]);
const CONTEXT_TOPICS = new Set([
  "học bổng khuyến khích học tập", "điều kiện tốt nghiệp và xếp loại tốt nghiệp",
  "quy định điểm rèn luyện", "số tín chỉ được đăng ký", "quy định đánh giá kết quả học tập",
  "cảnh báo kết quả học tập",
  "quy định miễn giảm học phí", "quy định học lại và học cải thiện",
]);
const LOOKUP_FILTER_FIELDS = new Set(["category", "status", "attempt_type", "progress", "kind", "plan"]);
const LOOKUP_FILTER_VALUES = new Set([
  "academic", "school", "student", "academic|school", "academic|student", "school|student", "academic|school|student",
  "first", "retake", "improvement", "passed", "failed", "in_progress", "not_registered", "required", "elective",
  "major", "orientation", "preference", "hoc bong", "da khac phuc", "chua khac phuc", "da xac thuc",
  "chua xac thuc", "da xac minh", "chua xac minh", "da chi tra", "het hieu luc", "con hieu luc",
]);
const LOOKUP_VIEWS = new Set(["records", "options", "standards", "semesters", "missing_required"]);

const CONTEXT_INTENTS = new Set([
  "term_courses", "term_grades", "course_review", "grade_analysis", "grade_summary",
  "gpa_impact", "gpa_projection", "improvement", "exam_advice", "scholarship",
  "graduation", "diploma", "training", "schedule", "exams", "policy", "study_plan",
  "course_history", "failure_scenario", "improvement_options", "grade_weakness",
  "academic_analysis",
]);
const TERM_REFERENCES = new Set(["previous", "current", "next", "page", "previous_reference"]);
const CONTEXT_SOURCES = new Set(["handbook", "portal", "page", "calculation"]);
const GRADE_LETTERS = new Set(["A+", "A", "B+", "B", "C+", "C", "D+", "D", "F+", "F"]);

function boundedInteger(value, maximum) {
  return Number.isInteger(value) && value > 0 && value <= maximum;
}

function safeContext(value) {
  if (!value || typeof value !== "object") return null;
  const context = {
    tools: Array.isArray(value.tools) ? value.tools.filter((tool) => CONTEXT_TOOLS.has(tool)).slice(0, 4) : [],
    handbook_topic: CONTEXT_TOPICS.has(value.handbook_topic) ? value.handbook_topic : null,
    schedule_date: typeof value.schedule_date === "string" && /^\d{4}-\d{2}-\d{2}$/.test(value.schedule_date)
      ? value.schedule_date : null,
  };
  if (typeof value.week_start === "string" && /^\d{4}-\d{2}-\d{2}$/.test(value.week_start)) {
    context.week_start = value.week_start;
  }
  if (CONTEXT_INTENTS.has(value.intent)) context.intent = value.intent;
  if (boundedInteger(value.term, 40)) context.term = value.term;
  if (TERM_REFERENCES.has(value.term_reference)) context.term_reference = value.term_reference;
  if (Array.isArray(value.academic_years)) {
    context.academic_years = value.academic_years.filter(year => boundedInteger(year, 20)).slice(0, 5);
  }
  if (typeof value.academic_year === "string" && /^\d{4}-\d{4}$/.test(value.academic_year)) {
    context.academic_year = value.academic_year;
  }
  if (value.semester_in_year === 1 || value.semester_in_year === 2) {
    context.semester_in_year = value.semester_in_year;
  }
  if (["current", "previous"].includes(value.academic_year_reference)) {
    context.academic_year_reference = value.academic_year_reference;
  }
  if (value.analysis && typeof value.analysis === "object") {
    const {subject, operation, measure, attempt_filter, order, improvement_limit, limit_requested, priority} = value.analysis;
    if (["gpa", "course_groups", "score_change"].includes(subject) &&
        ["lookup", "compare", "rank", "plan"].includes(operation)) {
      context.analysis = {subject, operation};
      if (["semester", "year", "cumulative", "area", "curriculum_kind", "score_gain"].includes(measure)) context.analysis.measure = measure;
      if (["prior_failure", "any_repeat"].includes(attempt_filter)) context.analysis.attempt_filter = attempt_filter;
      if (["highest", "lowest"].includes(order)) context.analysis.order = order;
      if (improvement_limit === 0 || boundedInteger(improvement_limit, 10)) context.analysis.improvement_limit = improvement_limit;
      if (limit_requested === true) context.analysis.limit_requested = true;
      if (priority === "graduation_progress") context.analysis.priority = priority;
    }
  }
  if (typeof value.course_code === "string" && /^[A-Z]{2,8}-?\d{2,6}[A-Z]?$/.test(value.course_code)) {
    context.course_code = value.course_code;
  }
  if (Array.isArray(value.sources)) {
    context.sources = value.sources.filter(source => CONTEXT_SOURCES.has(source)).slice(0, 4);
  }
  if (value.assumptions && typeof value.assumptions === "object") {
    const { new_credits, grade_letter, target_class, target_gpa, failure_count, goal } = value.assumptions;
    const assumptions = {};
    if (boundedInteger(new_credits, 180)) assumptions.new_credits = new_credits;
    if (GRADE_LETTERS.has(grade_letter)) assumptions.grade_letter = grade_letter;
    if (target_class === "good" || target_class === "excellent") assumptions.target_class = target_class;
    if (Number.isFinite(target_gpa) && target_gpa >= 0 && target_gpa <= 4) assumptions.target_gpa = target_gpa;
    if (boundedInteger(failure_count, 20)) assumptions.failure_count = failure_count;
    if (goal === "on_time" || goal === "gpa") assumptions.goal = goal;
    if (Object.keys(assumptions).length) context.assumptions = assumptions;
  }
  const comparison = value.comparison;
  if (comparison && ["terms", "years"].includes(comparison.kind) &&
      Array.isArray(comparison.periods) && comparison.periods.length <= 8 &&
      comparison.periods.every((p) => typeof p === "string" && /^(?:[1-9]|[1-3][0-9]|40|current|previous)$/.test(p)) &&
      Array.isArray(comparison.metrics) && comparison.metrics.length >= 1 && comparison.metrics.length <= 3 &&
      comparison.metrics.every((m) => ["gpa", "training", "tuition"].includes(m)) &&
      (comparison.academic_year == null || /^(?:19|20)\d{2}-(?:19|20)\d{2}$/.test(comparison.academic_year))) {
    context.comparison = {
      kind: comparison.kind, periods: comparison.periods, metrics: comparison.metrics,
      academic_year: comparison.academic_year ?? null,
    };
  }
  const lookup = value.lookup;
  const validLookupDate = (candidate) => candidate == null ||
    (typeof candidate === "string" && /^\d{4}-\d{2}-\d{2}$/.test(candidate) &&
      Number.isFinite(Date.parse(candidate)) && new Date(candidate).toISOString().slice(0, 10) === candidate);
  if (lookup && typeof lookup === "object" && CONTEXT_TOOLS.has(lookup.tool) &&
      context.tools.includes(lookup.tool) &&
      (lookup.term == null || (Number.isInteger(lookup.term) && lookup.term >= 1 && lookup.term <= 40)) &&
      validLookupDate(lookup.date_from) && validLookupDate(lookup.date_to) &&
      (lookup.date_from == null || lookup.date_to == null || lookup.date_from <= lookup.date_to) &&
      (lookup.weekday == null || (Number.isInteger(lookup.weekday) && lookup.weekday >= 0 && lookup.weekday <= 6)) &&
      (lookup.daypart == null || ["sang", "chieu", "toi"].includes(lookup.daypart)) &&
      (lookup.course_code == null || (typeof lookup.course_code === "string" && /^[A-Z]{1,8}[0-9]{1,8}$/.test(lookup.course_code)))) {
    const filters = lookup.filters ?? [];
    const validFilters = Array.isArray(filters) && filters.length <= 8 && filters.every((filter) =>
      filter && LOOKUP_FILTER_FIELDS.has(filter.field) && ["eq", "contains", "oneof"].includes(filter.op) &&
      LOOKUP_FILTER_VALUES.has(filter.value));
    context.lookup = {
      tool: lookup.tool, term: lookup.term ?? null, date_from: lookup.date_from ?? null,
      date_to: lookup.date_to ?? null, course_code: lookup.course_code ?? null,
      filters: validFilters ? filters.map(({ field, op, value }) => ({ field, op, value })) : [],
      history: lookup.history === true, view: LOOKUP_VIEWS.has(lookup.view) ? lookup.view : "records",
      weekday: lookup.weekday ?? null, daypart: lookup.daypart ?? null,
      requires_repeat: lookup.requires_repeat === true || !validFilters ||
        (lookup.view != null && !LOOKUP_VIEWS.has(lookup.view)),
    };
  }
  return context;
}

function element(tag, text = "", attrs = {}) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
  node.textContent = text;
  return node;
}

class WidgetError extends Error {}
class SessionError extends WidgetError {}

function apiUrl(value) {
  const url = new URL(value, location.href);
  const loopback = ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
  if ((url.protocol !== "https:" && !(url.protocol === "http:" && loopback)) ||
      url.username || url.password || url.hash || url.search) {
    throw new WidgetError("Địa chỉ API của trợ lý chưa hợp lệ.");
  }
  return url;
}

function handbookLabel(source) {
  return [
    source.article_title || source.chapter_title || source.part_title || "Sổ tay sinh viên",
    source.article != null && "Điều " + source.article,
    source.clauses?.length && "Khoản " + source.clauses.join(", "),
    source.page_start != null && "Trang " + source.page_start +
      (source.page_end && source.page_end !== source.page_start ? "–" + source.page_end : ""),
  ].filter(Boolean).join(" · ");
}

function sourceDetails(data) {
  const details = document.createDocumentFragment();
  if (data.page_source) {
    const source = data.page_source;
    const stamp = new Date(source.captured_at);
    const date = Number.isFinite(stamp.getTime()) ? " · " + SOURCE_DATE.format(stamp) : "";
    details.append(element("p", "Trang đang xem: " + source.title + (source.term ? " · Kỳ " + source.term : "") + date));
  }
  if (data.sources?.length) {
    const handbook = element("details");
    handbook.append(element("summary", "Trích dẫn sổ tay"));
    for (const source of data.sources) {
      handbook.append(element("p", handbookLabel(source)));
      for (const evidence of source.evidence ?? []) handbook.append(element("p", evidence));
    }
    details.append(handbook);
  }
  if (data.live_sources?.length) {
    const portal = element("details");
    portal.append(element("summary", "Nguồn dữ liệu cổng sinh viên"));
    const sources = element("ul");
    for (const source of data.live_sources) {
      const stamp = new Date(source.retrieved_at);
      const time = source.retrieved_at && Number.isFinite(stamp.getTime()) ? " · " + SOURCE_DATE.format(stamp) : "";
      sources.append(element("li", source.label + (source.status === "ok" ? "" : " · Chưa có kết quả") + time));
    }
    portal.append(sources);
    details.append(portal);
  }
  return details;
}

function copyResult(data, button) {
  const text = [data.answer];
  for (const table of [...(data.page_tables ?? []), ...(data.tables ?? [])]) {
    if (table.rows.length) text.push([table.title, table.columns.join(" | "), ...table.rows.map(row => row.join(" | "))].join("\n"));
  }
  if (data.page_source) text.push("Trang đang xem · " + data.page_source.title);
  if (data.sources?.length) text.push("Trích dẫn sổ tay\n" + data.sources.map(source =>
    [handbookLabel(source), ...(source.evidence ?? [])].join("\n")).join("\n\n"));
  if (data.live_sources?.length) text.push("Nguồn dữ liệu cổng sinh viên\n" + data.live_sources.map(source =>
    source.label + (source.status === "ok" ? "" : " · Chưa có kết quả")).join("\n"));
  return navigator.clipboard.writeText(text.join("\n\n")).then(
    () => { button.textContent = "Đã sao chép"; },
    () => { button.textContent = "Không sao chép được"; },
  );
}

async function readReply(response, showStatus) {
  if (!response.ok) {
    if (response.status === 401 || response.status === 403) {
      throw new SessionError("Phiên cổng sinh viên chưa có quyền hoặc đã hết hạn.");
    }
    throw new WidgetError("Dịch vụ trợ lý hoặc cổng sinh viên đang gián đoạn. Hãy thử lại.");
  }
  if (!response.headers.get("content-type")?.includes("application/x-ndjson") || !response.body) {
    throw new WidgetError("Máy chủ trả về phản hồi không đúng định dạng.");
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = "";
  let result;
  function consume(line) {
    if (!line.trim()) return;
    const item = JSON.parse(line);
    if (item.type === "status" && STAGES[item.stage]) showStatus(STAGES[item.stage]);
    if (item.type === "error") throw new WidgetError("Trợ lý gặp lỗi khi xử lý câu hỏi. Hãy thử lại.");
    if (item.type === "result") result = item.data;
  }
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      pending += value;
      if (pending.length > 1_000_000) throw new WidgetError("Phản hồi từ trợ lý vượt quá giới hạn.");
      let lineEnd;
      while ((lineEnd = pending.indexOf("\n")) >= 0) {
        consume(pending.slice(0, lineEnd));
        pending = pending.slice(lineEnd + 1);
      }
    }
    consume(pending);
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
  if (typeof result?.answer !== "string") throw new WidgetError("Kết nối đóng trước khi có câu trả lời.");
  return result;
}

class UniGuideChat extends HTMLElement {
  #owner = null;
  #id = null;
  #context = null;
  #pending = null;
  #restore = null;
  #log;
  #panel;
  #launcher;
  #error;
  #status;
  #input;
  #send;

  constructor() {
    super();
    const root = this.attachShadow({ mode: "open" });
    root.append(element("link", "", { rel: "stylesheet", href: new URL("./uniguide-widget.css", import.meta.url) }));
    this.#panel = element("section", "", {
      id: "uniguide-panel", class: "panel", hidden: "", role: "dialog", "aria-labelledby": "uniguide-title",
    });
    const header = element("header");
    const expand = element("button", "⤢", { type: "button", class: "icon-button", "aria-label": "Mở rộng khung trò chuyện", title: "Mở rộng / Thu gọn" });
    const minimize = element("button", "−", { type: "button", class: "icon-button", "aria-label": "Thu nhỏ", title: "Thu nhỏ" });
    const close = element("button", "×", { type: "button", class: "icon-button", "aria-label": "Đóng và xóa cuộc trò chuyện", title: "Đóng cuộc trò chuyện" });
    header.append(
      element("img", "", { src: LOGO_URL, alt: "", class: "brand-logo" }),
      element("strong", "UniMate AI", { id: "uniguide-title" }),
      expand,
      minimize,
      close,
    );
    const resizeNW = element("div", "", { class: "resize-handle resize-nw", "aria-hidden": "true", title: "Kéo để đổi kích thước" });
    const resizeW = element("div", "", { class: "resize-handle resize-w", "aria-hidden": "true" });
    const resizeN = element("div", "", { class: "resize-handle resize-n", "aria-hidden": "true" });
    this.#log = element("div", "", { class: "log", role: "log", "aria-label": "Hội thoại" });
    this.#status = element("p", "", { class: "status", role: "status" });
    this.#error = element("p", "", { class: "status error", role: "alert", hidden: "" });
    this.#input = element("textarea", "", { rows: "1", maxlength: "2000", placeholder: "Nhập câu hỏi…", "aria-label": "Câu hỏi của bạn" });
    this.#send = element("button", "Gửi", { type: "submit", class: "send" });
    const form = element("form");
    form.append(this.#input, this.#send);
    const feedback = element("div");
    feedback.append(this.#status, this.#error);
    this.#panel.append(resizeNW, resizeW, resizeN, header, this.#log, feedback, form);

    expand.onclick = () => {
      if (this.#panel.style) {
        this.#panel.style.removeProperty("--panel-w");
        this.#panel.style.removeProperty("--panel-h");
      }
      const next = !this.#panel.classList?.toggle("is-expanded");
      expand.textContent = this.#panel.classList?.contains("is-expanded") ? "⤡" : "⤢";
      expand.setAttribute("aria-pressed", String(!next));
    };

    const bindResize = (handle, axis) => {
      handle.addEventListener("pointerdown", (startEvent) => {
        if (typeof this.#panel.getBoundingClientRect !== "function" || !this.#panel.style) return;
        startEvent.preventDefault();
        this.#panel.classList?.remove("is-expanded");
        expand.textContent = "⤢";
        const rect = this.#panel.getBoundingClientRect();
        const startX = startEvent.clientX;
        const startY = startEvent.clientY;
        const onMove = (moveEvent) => {
          if (axis === "both" || axis === "x") {
            const nextW = Math.min(window.innerWidth - 24, Math.max(320, rect.width + (startX - moveEvent.clientX)));
            this.#panel.style.setProperty("--panel-w", `${Math.round(nextW)}px`);
          }
          if (axis === "both" || axis === "y") {
            const nextH = Math.min(window.innerHeight - 88, Math.max(300, rect.height + (startY - moveEvent.clientY)));
            this.#panel.style.setProperty("--panel-h", `${Math.round(nextH)}px`);
          }
        };
        const onUp = () => {
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onUp);
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
      });
    };
    bindResize(resizeNW, "both");
    bindResize(resizeW, "x");
    bindResize(resizeN, "y");
    this.#launcher = element("button", "", {
      type: "button", class: "launcher", "aria-expanded": "false", "aria-controls": "uniguide-panel",
    });
    this.#launcher.append(element("img", "", {
      src: LOGO_URL, alt: "", class: "brand-logo",
    }), "Trợ lý UniMate");
    root.append(this.#panel, this.#launcher);
    this.#emptyLog();

    this.#launcher.onclick = () => this.#setOpen(this.#panel.hidden, true);
    minimize.onclick = () => this.#setOpen(false, true);
    close.onclick = () => {
      this.reset();
      this.#launcher.focus();
    };
    this.#panel.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        event.stopPropagation();
        this.#setOpen(false, true);
      }
    });
    this.#input.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        if (!this.#pending) form.requestSubmit();
      }
    });
    form.onsubmit = (event) => {
      event.preventDefault();
      void this.#submit();
    };
  }

  connectedCallback() {
    window.addEventListener("pagehide", this.#onPageHide);
    window.addEventListener("pageshow", this.#onPageShow);
    void this.#restoreSession();
  }

  disconnectedCallback() {
    window.removeEventListener("pagehide", this.#onPageHide);
    window.removeEventListener("pageshow", this.#onPageShow);
    this.#clearMemory();
  }

  // The host must call this immediately when its authenticated identity changes.
  reset() {
    this.#writeState(null);
    this.#clearMemory();
  }

  #onPageHide = () => this.#clearMemory();
  #onPageShow = (event) => {
    if (event.persisted) void this.#restoreSession();
  };

  #clearMemory() {
    this.#pending?.abort();
    this.#restore?.abort();
    this.#restore = this.#pending = null;
    this.#id = this.#context = this.#owner = null;
    this.#status.textContent = "";
    this.#send.disabled = false;
    this.#input.value = "";
    this.#clearError();
    this.#emptyLog();
    this.#setOpen(false);
  }

  #key() {
    return "uniguide.chat.v1:" + (this.getAttribute("storage-key") ||
      [this.getAttribute("api-url"), this.getAttribute("auth-url")].join("|"));
  }

  #writeState(value) {
    try {
      if (value) sessionStorage.setItem(this.#key(), JSON.stringify(value));
      else sessionStorage.removeItem(this.#key());
    } catch {
      // Embedding can continue when browser storage is disabled.
    }
  }

  #persist() {
    if (this.#owner && this.#id) {
      this.#writeState({ owner: this.#owner, id: this.#id, context: this.#context, open: !this.#panel.hidden });
    }
  }

  async #access(signal) {
    let session;
    if (typeof this.getAccess === "function") {
      session = await this.getAccess({ signal });
    } else {
      const url = apiUrl(this.getAttribute("auth-url") || "/api/uniguide/widget-token");
      if (url.origin !== location.origin) throw new WidgetError("Điểm cấp quyền phải cùng origin với website.");
      const response = await fetch(url, {
        method: "POST", credentials: "same-origin", cache: "no-store", redirect: "error", signal,
      });
      if (response.status === 401 || response.status === 403) {
        throw new SessionError("Phiên cổng sinh viên chưa có quyền hoặc đã hết hạn.");
      }
      if (!response.ok) {
        throw new WidgetError("Không thể kiểm tra phiên cổng sinh viên lúc này.");
      }
      session = await response.json();
    }
    if (typeof session?.session_key !== "string" || !session.session_key || session.session_key.length > 256) {
      throw new WidgetError("Website chưa cung cấp phiên truy cập cho trợ lý.");
    }
    return session;
  }

  #applySession(session, allowRestore) {
    if (this.#owner === session.session_key) return;
    this.#id = this.#context = null;
    this.#emptyLog();
    this.#owner = session.session_key;
    let saved;
    try {
      saved = JSON.parse(sessionStorage.getItem(this.#key()));
    } catch {
      // A fresh conversation is available without saved state.
    }
    if (saved?.owner === this.#owner && typeof saved?.id === "string" && /^[a-f\d-]{36}$/i.test(saved.id)) {
      this.#id = saved.id;
      this.#context = safeContext(saved.context);
      if (this.#context) {
        this.#emptyLog("Đã khôi phục chủ đề. Bạn có thể hỏi tiếp.");
      }
      if (allowRestore && saved.open) this.#setOpen(true);
    } else {
      this.#writeState(null);
    }
  }

  async #restoreSession() {
    this.#restore?.abort();
    const controller = new AbortController();
    this.#restore = controller;
    try {
      const session = await this.#access(controller.signal);
      if (!controller.signal.aborted) this.#applySession(session, true);
    } catch (error) {
      if (!controller.signal.aborted && error instanceof SessionError) this.#writeState(null);
      // The launcher stays available and authorization is retried on the next turn.
    } finally {
      if (this.#restore === controller) this.#restore = null;
    }
  }

  #setOpen(open, focus = false) {
    this.#panel.hidden = !open;
    this.#launcher.setAttribute("aria-expanded", String(open));
    if (focus) (open ? this.#input : this.#launcher).focus();
    this.#persist();
  }

  #emptyLog(message = GREETING) {
    this.#log.replaceChildren(element("p", message, { class: "message assistant" }));
  }

  #clearError() {
    this.#error.textContent = "";
    this.#error.hidden = true;
  }

  #appendResult(data) {
    const article = element("article", "", { class: "message assistant" });
    article.append(renderMarkdown(data.answer));
    for (const table of data.page_tables ?? []) {
      if (!table.rows.length) continue;
      article.append(element("h3", "Màn hình · " + table.title), renderTable(table.columns, table.rows));
      if (table.truncated) article.append(element("p", "Bảng màn hình đã được rút gọn."));
    }
    for (const table of data.tables ?? []) {
      if (!table.rows.length) continue;
      article.append(element("h3", table.title), renderTable(table.columns, table.rows));
      if (table.truncated) article.append(element("p", "Bảng đã được rút gọn."));
    }
    article.append(sourceDetails(data));
    if (data.mode === "fallback") {
      const message = data.fallback_reason === "rate_limit"
        ? "Gemini đang giới hạn lượt gọi · Đã dùng chế độ dự phòng"
        : "Gemini không khả dụng · Đã dùng chế độ dự phòng";
      article.append(element("p", message, { class: "status" }));
    }
    this.#log.append(article);
    this.#scrollLog();
  }

  #scrollLog() {
    while (this.#log.childElementCount > 25) this.#log.firstElementChild.remove();
    this.#log.scrollTop = this.#log.scrollHeight;
  }

  async #submit() {
    const question = this.#input.value.trim();
    if (!question || this.#pending) return;
    this.#restore?.abort();
    const controller = new AbortController();
    this.#pending = controller;
    this.#send.disabled = true;
    this.#clearError();
    this.#status.textContent = "Đang kiểm tra quyền truy cập…";
    const signal = controller.signal;
    try {
      const session = await this.#access(signal);
      if (signal.aborted) return;
      this.#applySession(session, false);
      const url = apiUrl(this.getAttribute("api-url") || "/api/v1/agent/chat");
      if (!session.access_token && url.origin !== location.origin) {
        throw new WidgetError("Website chưa cấp mã truy cập cho API UniMate.");
      }
      url.pathname = url.pathname.replace(/\/$/, "") + "/stream";
      this.#id ??= crypto.randomUUID();
      this.#log.append(element("p", question, { class: "message user" }));
      this.#scrollLog();
      this.#input.value = "";
      const headers = { "Content-Type": "application/json", Accept: "application/x-ndjson" };
      if (session.access_token) headers.Authorization = "Bearer " + session.access_token;
      const requestBody = { question, conversation_id: this.#id, context: this.#context };
      if (typeof this.getPageContext === "function") {
        const pageContext = this.getPageContext();
        if (pageContext) requestBody.page_context = pageContext;
      }
      const response = await fetch(url, {
        method: "POST", headers, credentials: "same-origin", cache: "no-store", redirect: "error", signal,
        body: JSON.stringify(requestBody),
      });
      const result = await readReply(response, (message) => {
        if (!signal.aborted) this.#status.textContent = message;
      });
      if (signal.aborted) return;
      this.#context = safeContext(result.context);
      this.#persist();
      this.#appendResult(result);
    } catch (error) {
      if (signal.aborted) return;
      if (error instanceof SessionError) {
        this.#writeState(null);
        this.#id = this.#context = this.#owner = null;
        this.#input.value = "";
        this.#emptyLog();
      } else if (!this.#input.value) {
        this.#input.value = question;
      }
      this.#error.textContent = error instanceof WidgetError
        ? error.message : "Không thể kết nối với trợ lý. Hãy thử lại.";
      this.#error.hidden = false;
    } finally {
      if (this.#pending === controller) {
        this.#pending = null;
        this.#status.textContent = "";
        this.#send.disabled = false;
      }
    }
  }
}

if (!customElements.get("uniguide-chat")) customElements.define("uniguide-chat", UniGuideChat);
