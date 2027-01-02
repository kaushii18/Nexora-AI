(() => {
  "use strict";
  const { config } = window.Nexora;

  const FORBIDDEN_URL_CHARS =
    /[\u0000-\u001f\u007f-\u009f\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff\s\\<>"'`]/;
  const HOSTNAME_LABEL = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/i;
  const IPV4_ADDRESS = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/;
  const SOURCE_ID_PATTERN = /^S[1-9]\d*$/i;

  function isValidHostname(hostname) {
    if (!hostname || hostname.includes("%")) return false;
    if (hostname.startsWith("[") && hostname.endsWith("]")) {
      return hostname.length > 2;
    }
    const ipv4 = hostname.match(IPV4_ADDRESS);
    if (ipv4) {
      return ipv4.slice(1).every((part) => {
        const value = Number(part);
        return Number.isInteger(value) && value >= 0 && value <= 255;
      });
    }
    if (
      hostname.length > 253 ||
      hostname.startsWith(".") ||
      hostname.endsWith(".") ||
      !hostname.includes(".")
    ) {
      return false;
    }
    const labels = hostname.split(".");
    if (/^\d+$/.test(labels[labels.length - 1])) return false;
    return labels.every((label) => HOSTNAME_LABEL.test(label));
  }

  function sanitizeSourceUrl(value) {
    if (typeof value !== "string") return null;
    const cleaned = value.trim();
    if (!cleaned || FORBIDDEN_URL_CHARS.test(cleaned)) return null;
    const schemeEnd = cleaned.indexOf("://");
    if (schemeEnd === -1) return null;
    const scheme = cleaned.slice(0, schemeEnd).toLowerCase();
    if (scheme !== "http" && scheme !== "https") return null;
    const authority = cleaned.slice(schemeEnd + 3).split(/[/?#]/, 1)[0];
    if (
      !authority ||
      authority.includes("@") ||
      authority.includes("%") ||
      authority.endsWith(":")
    ) {
      return null;
    }
    const rawHost = authority.startsWith("[")
      ? authority.slice(0, authority.indexOf("]") + 1)
      : authority.split(":", 1)[0];
    if (!rawHost || !isValidHostname(rawHost)) return null;
    let parsed;
    try {
      parsed = new URL(cleaned);
    } catch {
      return null;
    }
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
    if (parsed.username || parsed.password) return null;
    if (/:0$/.test(authority) || parsed.port === "0") return null;
    if (!isValidHostname(parsed.hostname)) return null;
    return cleaned;
  }

  function normalizeSource(raw) {
    if (!raw || typeof raw !== "object") return null;
    const title = typeof raw.title === "string" ? raw.title.trim() : "";
    if (!title) return null;
    const rawId = typeof raw.id === "string" ? raw.id.trim() : "";
    const id = SOURCE_ID_PATTERN.test(rawId) ? rawId.toUpperCase() : null;
    const publishedDate =
      typeof raw.published_date === "string" && raw.published_date.trim()
        ? raw.published_date.trim()
        : null;
    return {
      id,
      title,
      url: sanitizeSourceUrl(raw.url),
      published_date: publishedDate,
    };
  }

  function normalizeSources(rawSources) {
    if (!Array.isArray(rawSources)) return [];
    const normalized = [];
    for (const item of rawSources) {
      const source = normalizeSource(item);
      if (source) normalized.push(source);
    }
    return normalized;
  }

  function normalizeMessage(message) {
    if (
      !message ||
      (message.role !== "user" && message.role !== "assistant") ||
      typeof message.content !== "string"
    ) {
      return null;
    }
    const normalized = {
      role: message.role,
      content: message.content,
    };
    if (typeof message.model === "string" && message.model.trim()) {
      normalized.model = message.model;
    }
    if (message.role === "assistant" && Array.isArray(message.sources)) {
      const sources = normalizeSources(message.sources);
      if (sources.length) normalized.sources = sources;
    }
    if (message.failed === true) {
      normalized.failed = true;
      if (typeof message.error === "string" && message.error.trim()) {
        normalized.error = message.error;
      }
      if (typeof message.errorCode === "string" && message.errorCode.trim()) {
        normalized.errorCode = message.errorCode;
      }
    }
    if (typeof message.timestamp === "string" && message.timestamp) {
      normalized.timestamp = message.timestamp;
    }
    return normalized;
  }

  function load() {
    const defaults = {
      conversations: [],
      activeId: null,
      settings: { ...config.defaultSettings },
    };
    try {
      const saved = JSON.parse(localStorage.getItem(config.storageKey));
      if (!Array.isArray(saved?.conversations)) return defaults;
      const seenIds = new Set();
      const conversations = [];
      for (const chat of saved.conversations) {
        if (
          typeof chat?.id !== "string" ||
          !chat.id.trim() ||
          seenIds.has(chat.id) ||
          !Array.isArray(chat.messages)
        ) {
          continue;
        }
        const normalizedMessages = [];
        let valid = true;
        for (const message of chat.messages) {
          const item = normalizeMessage(message);
          if (!item) {
            valid = false;
            break;
          }
          normalizedMessages.push(item);
        }
        if (!valid) continue;
        seenIds.add(chat.id);
        conversations.push({
          id: chat.id,
          title: typeof chat.title === "string" ? chat.title : "",
          messages: normalizedMessages,
          ...(typeof chat.updatedAt === "string" && chat.updatedAt
            ? { updatedAt: chat.updatedAt }
            : {}),
        });
      }
      const settings = saved.settings ?? {};
      return {
        conversations,
        activeId: conversations.some((chat) => chat.id === saved.activeId)
          ? saved.activeId
          : null,
        settings: {
          systemPrompt:
            typeof settings.systemPrompt === "string"
              ? settings.systemPrompt.slice(0, config.maxSystemPrompt)
              : "",
          temperature:
            Number.isFinite(settings.temperature) &&
            settings.temperature >= 0 &&
            settings.temperature <= 2
              ? settings.temperature
              : null,
          maxOutputTokens:
            Number.isInteger(settings.maxOutputTokens) &&
            settings.maxOutputTokens >= 1 &&
            settings.maxOutputTokens <= config.maxOutputTokens
              ? settings.maxOutputTokens
              : null,
        },
      };
    } catch {
      return defaults;
    }
  }

  function save(state) {
    try {
      localStorage.setItem(config.storageKey, JSON.stringify(state));
      return true;
    } catch {
      return false;
    }
  }

  window.Nexora.storage = { load, save, sanitizeSourceUrl, normalizeSources };
})();
