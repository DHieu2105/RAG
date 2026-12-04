// Render the supported Markdown as DOM nodes. Raw HTML is always text.
function inline(parent, text) {
  const tokens = /(\x60[^\x60\n]+\x60|\*\*[^*\n]+\*\*|\*[^*\n]+\*|\[[^\]\n]+\]\([^\s)]+\))/g;
  let end = 0;
  for (const match of text.matchAll(tokens)) {
    parent.append(text.slice(end, match.index));
    const value = match[0];
    if (value.startsWith("[")) {
      const [, title, url] = value.match(/^\[([^\]]+)\]\((.+)\)$/);
      if (/^https?:\/\//i.test(url)) {
        const link = document.createElement("a");
        link.href = url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = title;
        parent.append(link);
      } else {
        parent.append(title);
      }
    } else {
      const width = value.startsWith("**") ? 2 : 1;
      const node = document.createElement(width === 2 ? "strong" : value.startsWith("\x60") ? "code" : "em");
      node.textContent = value.slice(width, -width);
      parent.append(node);
    }
    end = match.index + value.length;
  }
  parent.append(text.slice(end));
}

function cells(line) {
  return line.trim().replace(/^\||\|$/g, "").split("|").map((cell) => cell.trim());
}

export function renderTable(columns, rows, markdown = false) {
  const wrapper = document.createElement("div");
  wrapper.className = "table-wrap";
  wrapper.tabIndex = 0;
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const name of columns) {
    const cell = document.createElement("th");
    cell.scope = "col";
    if (markdown) inline(cell, String(name));
    else cell.textContent = String(name);
    head.append(cell);
  }
  const body = table.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const [index] of columns.entries()) {
      const value = String(values[index] ?? "");
      const cell = row.insertCell();
      if (markdown) inline(cell, value);
      else cell.textContent = value;
    }
  }
  wrapper.append(table);
  return wrapper;
}

export function renderMarkdown(text) {
  const content = document.createDocumentFragment();
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const listPattern = /^(?:([-+*])|(\d+)[.)])\s+(.+)$/;
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i].trim();
    if (!line) continue;
    const divider = (lines[i + 1] ?? "").includes("|") ? cells(lines[i + 1]) : [];
    if (/^\x60{3}/.test(line)) {
      const code = [];
      while (i + 1 < lines.length && !/^\s*\x60{3}/.test(lines[i + 1])) code.push(lines[++i]);
      if (i + 1 < lines.length) i += 1;
      const pre = document.createElement("pre");
      const node = document.createElement("code");
      node.textContent = code.join("\n");
      pre.append(node);
      content.append(pre);
    } else if (line.includes("|") && divider.length === cells(line).length &&
               divider.every((cell) => /^:?-+:?$/.test(cell))) {
      const headers = cells(line);
      i += 1;
      const rows = [];
      while ((lines[i + 1] ?? "").includes("|")) rows.push(cells(lines[++i]));
      content.append(renderTable(headers, rows, true));
    } else if (listPattern.test(line)) {
      const ordered = Boolean(line.match(listPattern)[2]);
      const list = document.createElement(ordered ? "ol" : "ul");
      for (;;) {
        const item = document.createElement("li");
        inline(item, lines[i].trim().match(listPattern)[3]);
        list.append(item);
        const next = (lines[i + 1] ?? "").trim().match(listPattern);
        if (!next || Boolean(next[2]) !== ordered) break;
        i += 1;
      }
      content.append(list);
    } else {
      const heading = line.match(/^#{1,6}\s+(.+)$/);
      const quoted = line.startsWith("> ");
      const node = document.createElement(heading ? "h3" : quoted ? "blockquote" : "p");
      inline(node, heading?.[1] ?? (quoted ? line.slice(2) : line));
      content.append(node);
    }
  }
  return content;
}
