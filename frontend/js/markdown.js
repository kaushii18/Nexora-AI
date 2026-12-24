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

  const heading = /^(#{1,4})\s+(.+)$/;
  const listItem = /^\s*([-+*]|\d+\.)\s+(.+)$/;
  const fence = /^\s*```\s*([\w+-]*)\s*$/;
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
    const lines = text.replace(/\r\n?/g, "\n").split("\n");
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
        const contents = [];
        while (i < lines.length && !/^\s*```\s*$/.test(lines[i]))
          contents.push(lines[i++]);
        if (i < lines.length) i++;
        const block = document.createElement("div");
        block.className = "code-block";
        const pre = document.createElement("pre");
        const code = document.createElement("code");
        code.textContent = contents.join("\n");
        pre.append(code);
        block.append(pre);
        body.append(block);
      } else if (title) {
        const element = document.createElement(`h${title[1].length}`);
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
        body.append(table);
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

  window.Nexora.markdown = { render };
})();
