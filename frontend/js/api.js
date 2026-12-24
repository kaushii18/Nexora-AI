(() => {
  "use strict";
  const { config } = window.Nexora;

  async function request(url, timeout, payload) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeout);
    try {
      const options = {
        signal: controller.signal,
        mode: "same-origin",
        cache: "no-store",
      };
      if (payload !== undefined) {
        options.method = "POST";
        options.headers = { "Content-Type": "application/json" };
        options.body = JSON.stringify(payload);
      }
      const response = await fetch(url, options);
      let data;
      try {
        data = JSON.parse(await response.text());
      } catch (error) {
        if (!(error instanceof SyntaxError)) throw error;
      }
      if (!response.ok) {
        const detail = data?.detail;
        if (typeof detail === "string" && detail) throw new Error(detail);
        if (Array.isArray(detail) && detail[0]?.msg)
          throw new Error(detail[0].msg);
        throw new Error(`The API returned HTTP ${response.status}.`);
      }
      if (!data || typeof data !== "object")
        throw new Error("The API returned an invalid response.");
      return data;
    } catch (error) {
      if (controller.signal.aborted)
        throw new Error("The request timed out. Please try again.");
      if (error instanceof TypeError)
        throw new Error(
          "Could not reach the Nexora API. Check your connection and try again.",
        );
      throw error;
    } finally {
      clearTimeout(timer);
    }
  }

  window.Nexora.api = {
    health: () => request(config.healthUrl, config.healthTimeout),
    chat: async (payload) => {
      const data = await request(config.chatUrl, config.chatTimeout, payload);
      if (typeof data.reply !== "string" || !data.reply.trim()) {
        throw new Error("The API returned an empty reply. Please try again.");
      }
      return data;
    },
  };
})();
