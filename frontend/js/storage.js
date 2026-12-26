(() => {
  "use strict";
  const { config } = window.Nexora;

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

  window.Nexora.storage = { load, save };
})();
