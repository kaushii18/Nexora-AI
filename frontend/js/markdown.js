(() => {
  "use strict";

  // Build DOM nodes directly. Model output is always treated as untrusted text.
  function inline(target, text) {
    const tokens =
      /`([^`\n]+)`|\*\*([^*\n]+)\*\*|\*([^*\n]+)\*|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/gi;
    let offset = 0;
    for (const match of text.matchAll(tokens)) {
      target.append(text.slice(offset, match.index));
      const node = document.createElement(
        match[1] ? "code" : match[2] ? "strong" : match[3] ? "em" : "a",
      );
      node.textContent = match[1] || match[2] || match[3] || match[4];
      if (match[1]) node.className = "inline-code";
      if (match[5]) {
        node.href = match[5];
        node.target = "_blank";
        node.rel = "noopener noreferrer";
      }
      target.append(node);
      offset = match.index + match[0].length;
    }
    target.append(text.slice(offset));
  }

  async function copyText(text) {
    if (navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch {
        // Fall through to legacy copy path.
      }
    }
    try {
      const area = document.createElement("textarea");
      area.value = text;
      area.setAttribute("readonly", "");
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.append(area);
      area.select();
      const copied = document.execCommand("copy");
      area.remove();
      return copied;
    } catch {
      return false;
    }
  }

  function createCopyIcon() {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("width", "13");
    svg.setAttribute("height", "13");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "1.9");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("x", "9");
    rect.setAttribute("y", "9");
    rect.setAttribute("width", "11");
    rect.setAttribute("height", "11");
    rect.setAttribute("rx", "2");
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", "M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1");
    svg.append(rect, path);
    return svg;
  }

  const heading = /^(#{1,6})\s+(.+)$/;
  const listItem = /^\s*([-+*]|\d+\.)\s+(.+)$/;
  const fence = /^\s*```\s*([\w+#.-]*)\s*$/;
  const divider = /^\s*(?:-{3,}|\*{3,})\s*$/;
  const quote = /^>\s?(.*)$/;
  const tableDivider = /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$/;
  const cells = (line) =>
    line
      .trim()
      .replace(/^\||\|$/g, "")
      .split("|")
      .map((cell) => cell.trim());

  function render(text) {
    const body = document.createElement("div");
    body.className = "markdown-body";
    const safeText = String(text ?? "");
    const lines = safeText.replace(/\r\n?/g, "\n").split("\n");
    const isTable = (i) =>
      lines[i]?.includes("|") &&
      tableDivider.test(lines[i + 1] ?? "") &&
      cells(lines[i]).length === cells(lines[i + 1]).length;
    const isBlock = (i) =>
      [heading, listItem, fence, divider, quote].some((pattern) =>
        pattern.test(lines[i]),
      ) || isTable(i);
    let i = 0;
    while (i < lines.length) {
      const line = lines[i++];
      if (!line.trim()) continue;
      const codeFence = line.match(fence);
      const title = line.match(heading);
      const item = line.match(listItem);
      if (codeFence) {
        const language = (codeFence[1] || "code").toLowerCase();
        const contents = [];
        while (i < lines.length && !/^\s*```\s*$/.test(lines[i]))
          contents.push(lines[i++]);
        if (i < lines.length) i++;
        const source = contents.join("\n");
        const block = document.createElement("div");
        block.className = "code-block";
        const header = document.createElement("div");
        header.className = "code-block-header";
        const lang = document.createElement("span");
        lang.className = "code-lang";
        lang.textContent = language;
        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "code-copy-btn";
        copyBtn.setAttribute("aria-label", `Copy ${language} code`);
        const label = document.createElement("span");
        label.textContent = "Copy";
        copyBtn.append(createCopyIcon(), label);
        let resetTimer;
        copyBtn.addEventListener("click", async () => {
          const ok = await copyText(source);
          if (!ok) {
            label.textContent = "Failed";
          } else {
            copyBtn.classList.add("is-copied");
            label.textContent = "Copied";
          }
          clearTimeout(resetTimer);
          resetTimer = setTimeout(() => {
            copyBtn.classList.remove("is-copied");
            label.textContent = "Copy";
          }, 1800);
        });
        header.append(lang, copyBtn);
        const pre = document.createElement("pre");
        const code = document.createElement("code");
        code.textContent = source;
        pre.append(code);
        block.append(header, pre);
        body.append(block);
      } else if (title) {
        const level = Math.min(title[1].length, 4);
        const element = document.createElement(`h${level}`);
        inline(element, title[2]);
        body.append(element);
      } else if (divider.test(line)) {
        body.append(document.createElement("hr"));
      } else if (item) {
        const ordered = /\d/.test(item[1]);
        const list = document.createElement(ordered ? "ol" : "ul");
        if (ordered) list.start = parseInt(item[1], 10);
        let next = item;
        do {
          const li = document.createElement("li");
          inline(li, next[2]);
          list.append(li);
          next = lines[i]?.match(listItem);
          if (!next || /\d/.test(next[1]) !== ordered) break;
          i++;
        } while (true);
        body.append(list);
      } else if (quote.test(line)) {
        const block = document.createElement("blockquote");
        inline(block, line.match(quote)[1]);
        while (i < lines.length && quote.test(lines[i])) {
          block.append(document.createElement("br"));
          inline(block, lines[i++].match(quote)[1]);
        }
        body.append(block);
      } else if (isTable(i - 1)) {
        const wrap = document.createElement("div");
        wrap.className = "table-wrap";
        const table = document.createElement("table");
        const headers = cells(line);
        const addRow = (section, values, tag) => {
          const row = section.insertRow();
          headers.forEach((_, column) => {
            const cell = document.createElement(tag);
            inline(cell, values[column] ?? "");
            row.append(cell);
          });
        };
        addRow(table.createTHead(), headers, "th");
        const rows = table.createTBody();
        i++;
        while (
          i < lines.length &&
          lines[i].includes("|") &&
          cells(lines[i]).length === headers.length
        ) {
          addRow(rows, cells(lines[i++]), "td");
        }
        wrap.append(table);
        body.append(wrap);
      } else {
        const paragraph = document.createElement("p");
        inline(paragraph, line);
        while (i < lines.length && lines[i].trim() && !isBlock(i)) {
          paragraph.append(document.createElement("br"));
          inline(paragraph, lines[i++]);
        }
        body.append(paragraph);
      }
    }
    return body;
  }

  window.Nexora.markdown = { render, copyText };
})();
