"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

class FakeElement {
  constructor(tagName, namespace = null) {
    this.tagName = String(tagName).toLowerCase();
    this.namespace = namespace;
    this.className = "";
    this.attributes = new Map();
    this.children = [];
    this.textContentValue = "";
  }

  set textContent(value) {
    this.textContentValue = String(value ?? "");
    this.children = [];
  }

  get textContent() {
    if (this.children.length === 0) return this.textContentValue;
    return this.children
      .map((child) => (typeof child === "string" ? child : child.textContent))
      .join("");
  }

  get childNodes() {
    return this.children;
  }

  setAttribute(name, value) {
    this.attributes.set(name, String(value));
  }

  getAttribute(name) {
    return this.attributes.has(name) ? this.attributes.get(name) : null;
  }

  append(...nodes) {
    for (const node of nodes) {
      if (node !== undefined && node !== null) {
        this.children.push(node);
      }
    }
  }

  findAll(predicate, results = []) {
    if (predicate(this)) results.push(this);
    for (const child of this.children) {
      if (child instanceof FakeElement) {
        child.findAll(predicate, results);
      }
    }
    return results;
  }

  findByClass(className) {
    return this.findAll((el) =>
      el.className.split(/\s+/).filter(Boolean).includes(className),
    );
  }
}

function loadFrontendModules({ fetchImpl } = {}) {
  const store = new Map();
  const localStorage = {
    getItem: (key) => (store.has(key) ? store.get(key) : null),
    setItem: (key, value) => store.set(key, String(value)),
  };
  const document = {
    createElement: (tag) => new FakeElement(tag),
    createElementNS: (ns, tag) => new FakeElement(tag, ns),
  };
  const window = { Nexora: {} };
  const context = vm.createContext({
    window,
    document,
    localStorage,
    URL,
    AbortController,
    setTimeout,
    clearTimeout,
    fetch: fetchImpl || (async () => {
      throw new Error("fetch not mocked");
    }),
  });

  const jsDir = path.resolve(__dirname, "..", "js");
  for (const file of ["config.js", "storage.js", "markdown.js", "api.js"]) {
    const code = fs.readFileSync(path.join(jsDir, file), "utf8");
    vm.runInContext(code, context, { filename: file });
  }
  return { Nexora: window.Nexora, store };
}

test("renderSources renders valid HTTP/HTTPS sources with titles, IDs, domains, and dates", () => {
  const { Nexora } = loadFrontendModules();
  const section = Nexora.markdown.renderSources([
    {
      id: "S1",
      title: "FastAPI Documentation",
      url: "https://fastapi.tiangolo.com/tutorial/",
      published_date: "2026-12-20",
    },
    {
      id: "S2",
      title: "Plain HTTP IP",
      url: "http://93.184.216.34:8080/article",
      published_date: null,
    },
    {
      id: "S3",
      title: "IPv6 Source",
      url: "https://[2001:db8::1]/info",
      published_date: undefined,
    },
  ]);

  assert.ok(section);
  assert.equal(section.tagName, "section");
  assert.equal(section.className, "sources-section");
  assert.equal(section.getAttribute("aria-label"), "Sources");
  assert.equal(section.findByClass("sources-count")[0].textContent, "3");

  const links = section.findAll((el) => el.tagName === "a");
  assert.equal(links.length, 3);
  assert.equal(links[0].href, "https://fastapi.tiangolo.com/tutorial/");
  assert.equal(links[0].target, "_blank");
  assert.equal(links[0].rel, "noopener noreferrer");
  assert.equal(links[0].findByClass("source-id")[0].textContent, "S1");
  assert.equal(links[0].findByClass("source-title")[0].textContent, "FastAPI Documentation");
  assert.equal(links[0].findByClass("source-domain")[0].textContent, "fastapi.tiangolo.com");
  assert.equal(links[0].findByClass("source-date")[0].textContent, "2026-12-20");

  assert.equal(links[1].href, "http://93.184.216.34:8080/article");
  assert.equal(links[1].findByClass("source-date").length, 0);

  assert.equal(links[2].href, "https://[2001:db8::1]/info");
  assert.equal(links[2].findByClass("source-date").length, 0);
});

test("invalid URLs are never rendered as clickable links", () => {
  const { Nexora } = loadFrontendModules();
  const badUrls = [
    "",
    "   ",
    "/relative/path",
    "//example.com/path",
    "javascript:alert(1)",
    "data:text/html,<script>alert(1)</script>",
    "file:///etc/passwd",
    "ftp://example.com/file",
    "https://user:pass@example.com/path",
    "https://user@example.com/path",
    "https://:pass@example.com/path",
    "https://@example.com/path",
    "https://exa mple.com/path",
    "https://example.com/bad\x07path",
    "https://good.com\\@evil.com",
    "https://notadomain/path",
    "https://example.com:0/path",
    "https://example.com:/path",
    "https://123.456/path",
    "https://example%2ecom/path",
    "https://[invalid/path",
    null,
    undefined,
  ];

  const section = Nexora.markdown.renderSources(
    badUrls.map((url, idx) => ({
      id: `S${idx + 1}`,
      title: `Source ${idx + 1}`,
      url,
      published_date: null,
    })),
  );

  assert.ok(section);
  assert.equal(section.findAll((el) => el.tagName === "a").length, 0);
  const items = section.findByClass("source-item");
  assert.equal(items.length, badUrls.length);
  for (const item of items) {
    assert.ok(item.className.includes("is-invalid"));
    assert.equal(item.findByClass("source-link--disabled").length, 1);
    assert.equal(item.findByClass("source-meta-note")[0].textContent, "Link unavailable");
  }
});

test("missing or blank publication dates do not render date elements", () => {
  const { Nexora } = loadFrontendModules();
  const section = Nexora.markdown.renderSources([
    { id: "S1", title: "No date", url: "https://example.com/a", published_date: null },
    { id: "S2", title: "Blank date", url: "https://example.com/b", published_date: "   " },
  ]);

  assert.ok(section);
  assert.equal(section.findByClass("source-date").length, 0);
});

test("empty or unusable source lists do not render an empty Sources section", () => {
  const { Nexora } = loadFrontendModules();
  assert.equal(Nexora.markdown.renderSources([]), null);
  assert.equal(Nexora.markdown.renderSources(null), null);
  assert.equal(Nexora.markdown.renderSources(undefined), null);
  assert.equal(
    Nexora.markdown.renderSources([
      null,
      { id: "S1", title: "   ", url: "https://example.com/blank" },
      { id: "S2", url: "https://example.com/missing-title" },
    ]),
    null,
  );
});

test("untrusted titles, dates, and invalid citation IDs are rendered safely", () => {
  const { Nexora } = loadFrontendModules();
  const xssTitle = '<img src=x onerror="alert(1)"> <script>evil()</script>';
  const xssDate = '<b>2026-12-20</b>';
  const section = Nexora.markdown.renderSources([
    {
      id: "<script>S1</script>",
      title: xssTitle,
      url: "https://example.com/safe",
      published_date: xssDate,
    },
  ]);

  assert.ok(section);
  assert.equal(section.findAll((el) => el.tagName === "img").length, 0);
  assert.equal(section.findAll((el) => el.tagName === "script").length, 0);
  assert.equal(section.findAll((el) => el.tagName === "b").length, 0);
  assert.equal(section.findByClass("source-id").length, 0);
  assert.equal(section.findByClass("source-title")[0].textContent, xssTitle);
  assert.equal(section.findByClass("source-date")[0].textContent, xssDate);
});

test("markdown keeps unknown citation IDs as text and rejects credentialed links", () => {
  const { Nexora } = loadFrontendModules();
  const rendered = Nexora.markdown.render(
    "Claim [S99] and [Bad](https://user:pass@evil.example/path) and [Good](https://example.com/ok).",
  );
  const links = rendered.findAll((el) => el.tagName === "a");
  assert.equal(links.length, 1);
  assert.equal(links[0].href, "https://example.com/ok");
  assert.ok(rendered.textContent.includes("[S99]"));
  assert.ok(rendered.textContent.includes("[Bad](https://user:pass@evil.example/path)"));
});

test("storage normalizes persisted assistant sources and drops unsafe URLs", () => {
  const { Nexora } = loadFrontendModules();
  const saved = {
    activeId: "c1",
    conversations: [
      {
        id: "c1",
        title: "Search Chat",
        messages: [
          { role: "user", content: "Latest updates?" },
          {
            role: "assistant",
            content: "Answer [S1]",
            model: "gemini-3.5-flash-lite",
            sources: [
              {
                id: "s1",
                title: "  Valid Source  ",
                url: "https://example.com/news",
                published_date: " 2026-12-20 ",
              },
              {
                id: "bad-id",
                title: "Unsafe Link",
                url: "javascript:alert(1)",
                published_date: "  ",
              },
              {
                id: "S3",
                title: "   ",
                url: "https://example.com/empty-title",
              },
            ],
          },
          {
            role: "assistant",
            content: "Direct answer",
            sources: [],
          },
        ],
      },
    ],
  };
  assert.equal(Nexora.storage.save(saved), true);
  const loaded = Nexora.storage.load();
  const messages = loaded.conversations[0].messages;
  assert.deepStrictEqual(JSON.parse(JSON.stringify(messages[1].sources)), [
    {
      id: "S1",
      title: "Valid Source",
      url: "https://example.com/news",
      published_date: "2026-12-20",
    },
    {
      id: null,
      title: "Unsafe Link",
      url: null,
      published_date: null,
    },
  ]);
  assert.equal("sources" in messages[2], false);
});

test("api.chat defaults missing sources to an empty array", async () => {
  const { Nexora } = loadFrontendModules({
    fetchImpl: async () => ({
      ok: true,
      status: 200,
      text: async () =>
        JSON.stringify({
          reply: "Hello!",
          provider: "gemini",
          model: "gemini-3.5-flash-lite",
          usage: null,
        }),
    }),
  });
  const result = await Nexora.api.chat({ message: "Hi", history: [] });
  assert.deepStrictEqual(JSON.parse(JSON.stringify(result.sources)), []);
});
