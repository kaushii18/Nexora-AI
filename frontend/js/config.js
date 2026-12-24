(() => {
  "use strict";

  window.Nexora = {
    config: Object.freeze({
      healthUrl: "/api/health",
      chatUrl: "/api/chat",
      storageKey: "nexora.chat.v1",
      maxMessage: 16000,
      maxHistory: 50,
      maxSystemPrompt: 4000,
      maxOutputTokens: 8192,
      healthTimeout: 10000,
      chatTimeout: 120000,
      defaultSettings: Object.freeze({
        systemPrompt: "",
        temperature: null,
        maxOutputTokens: null,
      }),
    }),
  };
})();
