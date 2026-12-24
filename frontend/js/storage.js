(() => {
  "use strict";
  const { config } = window.Nexora;

  function load() {
    const defaults = {
      conversations: [],
      activeId: null,
      settings: { ...config.defaultSettings },
    };
    try {
      const saved = JSON.parse(localStorage.getItem(config.storageKey));
      if (!Array.isArray(saved?.conversations)) return defaults;
      const conversations = saved.conversations.filter(
        (chat) =>
          typeof chat?.id === "string" &&
          Array.isArray(chat.messages) &&
          chat.messages.every(
            (message) =>
              ["user", "assistant"].includes(message?.role) &&
              typeof message.content === "string",
          ),
      );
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
