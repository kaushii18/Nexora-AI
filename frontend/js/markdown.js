(() => {
  "use strict";

  const SOURCE_ID_PATTERN = /^S[1-9]\d*$/i;

  function safeSourceUrl(value) {
    const validator = window.Nexora?.storage?.sanitizeSourceUrl;
    if (typeof validator === "function") return validator(value);
    return null;
  }

  // Build DOM nodes directly. Model output is always treated as untrusted text.
  function inline(target, text) {
    const tokens =
      /`([^`\n]+)`|\*\*([^*\n]+)\*\*|\*([^*\n]+)\*|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/gi;
    let offset = 0;
    for (const match of text.matchAll(tokens)) {
      target.append(text.slice(offset, match.index));
      if (match[5]) {
        const href = safeSourceUrl(match[5]);
        if (href) {
          const link = document.createElement("a");
          link.textContent = match[4];
          link.href = href;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          target.append(link);
        } else {
          target.append(match[0]);
        }
      } else {
        const node = document.createElement(
          match[1] ? "code" : match[2] ? "strong" : "em",
        );
        node.textContent = match[1] || match[2] || match[3];
        if (match[1]) node.className = "inline-code";
        target.append(node);
      }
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

  function createSourceGlobeIcon() {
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
    const circle = document.createElementNS(
      "http://www.w3.org/2000/svg",
      "circle",
    );
    circle.setAttribute("cx", "12");
    circle.setAttribute("cy", "12");
    circle.setAttribute("r", "9");
    const meridian = document.createElementNS(
      "http://www.w3.org/2000/svg",
      "path",
    );
    meridian.setAttribute(
      "d",
      "M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18",
    );
    svg.append(circle, meridian);
    return svg;
  }

  function createExternalLinkIcon() {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("width", "13");
    svg.setAttribute("height", "13");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "1.9");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("class", "source-external-icon");
    svg.setAttribute("aria-hidden", "true");
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute(
      "d",
      "M14 4h6v6M10 14L20 4M18 14v4a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4",
    );
    svg.append(path);
    return svg;
  }

  function renderSources(sources) {
    if (!Array.isArray(sources) || !sources.length) return null;

    const list = document.createElement("ul");
    list.className = "sources-list";

    let renderedCount = 0;
    for (const source of sources) {
      if (!source || typeof source !== "object") continue;
      const titleText = typeof source.title === "string" ? source.title.trim() : "";
      if (!titleText) continue;

      const rawId = typeof source.id === "string" ? source.id.trim() : "";
      const sourceId = SOURCE_ID_PATTERN.test(rawId) ? rawId.toUpperCase() : null;
      const safeUrl = safeSourceUrl(source.url);
      const publishedDate =
        typeof source.published_date === "string" && source.published_date.trim()
          ? source.published_date.trim()
          : null;

      const item = document.createElement("li");
      item.className = safeUrl ? "source-item" : "source-item is-invalid";

      const container = document.createElement(safeUrl ? "a" : "div");
      container.className = safeUrl
        ? "source-link"
        : "source-link source-link--disabled";
      if (safeUrl) {
        container.href = safeUrl;
        container.target = "_blank";
        container.rel = "noopener noreferrer";
      }

      if (sourceId) {
        const badge = document.createElement("span");
        badge.className = "source-id";
        badge.textContent = sourceId;
        container.append(badge);
      }

      const body = document.createElement("span");
      body.className = "source-body";

      const title = document.createElement("span");
      title.className = "source-title";
      title.textContent = titleText;
      body.append(title);

      const meta = document.createElement("span");
      meta.className = "source-meta";
      if (safeUrl) {
        try {
          const domain = document.createElement("span");
          domain.className = "source-domain";
          domain.textContent = new URL(safeUrl).hostname;
          meta.append(domain);
        } catch {
          // Ignore malformed hostname extraction if URL parsing unexpectedly fails.
        }
      } else {
        const note = document.createElement("span");
        note.className = "source-meta-note";
        note.textContent = "Link unavailable";
        meta.append(note);
      }
      if (publishedDate) {
        const dateEl = document.createElement("span");
        dateEl.className = "source-date";
        dateEl.textContent = publishedDate;
        meta.append(dateEl);
      }
      if (meta.childNodes.length) {
        body.append(meta);
      }

      container.append(body);
      if (safeUrl) {
        container.append(createExternalLinkIcon());
      }

      item.append(container);
      list.append(item);
      renderedCount++;
    }

    if (!renderedCount) return null;

    const section = document.createElement("section");
    section.className = "sources-section";
    section.setAttribute("aria-label", "Sources");

    const header = document.createElement("div");
    header.className = "sources-header";
    const label = document.createElement("span");
    label.className = "sources-label";
    label.textContent = "Sources";
    const count = document.createElement("span");
    count.className = "sources-count";
    count.textContent = String(renderedCount);
    header.append(createSourceGlobeIcon(), label, count);

    section.append(header, list);
    return section;
  }

  window.Nexora.markdown = { render, renderSources, copyText };
})();
