(() => {
  "use strict";
  const { config } = window.Nexora;

  class ApiError extends Error {
    constructor(message, { status = null, code = null } = {}) {
      super(message);
      this.name = "ApiError";
      this.status = status;
      this.code = code;
    }
  }

  function extractErrorMessage(data, status) {
    const detail = data?.detail;
    if (typeof detail === "string" && detail.trim()) return detail.trim();
    if (Array.isArray(detail) && detail.length) {
      const first = detail[0];
      if (typeof first?.msg === "string" && first.msg.trim()) {
        const field = Array.isArray(first.loc)
          ? first.loc.filter((part) => part !== "body").join(".")
          : "";
        return field ? `${field}: ${first.msg.trim()}` : first.msg.trim();
      }
    }
    return `The API returned HTTP ${status}.`;
  }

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
        const code =
          typeof data?.code === "string" && data.code.trim()
            ? data.code.trim()
            : `http_${response.status}`;
        throw new ApiError(extractErrorMessage(data, response.status), {
          status: response.status,
          code,
        });
      }
      if (!data || typeof data !== "object") {
        throw new ApiError("The API returned an invalid response.", {
          status: response.status,
          code: "invalid_response",
        });
      }
      return data;
    } catch (error) {
      if (error instanceof ApiError) throw error;
      if (controller.signal.aborted) {
        throw new ApiError("The request timed out. Please try again.", {
          code: "timeout",
        });
      }
      if (error instanceof TypeError) {
        throw new ApiError(
          "Could not reach the Nexora API. Check your connection and try again.",
          { code: "network_error" },
        );
      }
      throw error;
    } finally {
      clearTimeout(timer);
    }
  }

  window.Nexora.api = {
    ApiError,
    health: () => request(config.healthUrl, config.healthTimeout),
    chat: async (payload) => {
      const data = await request(config.chatUrl, config.chatTimeout, payload);
      if (typeof data.reply !== "string" || !data.reply.trim()) {
        throw new ApiError(
          "The API returned an empty reply. Please try again.",
          { code: "empty_reply" },
        );
      }
      if (!Array.isArray(data.sources)) {
        data.sources = [];
      }
      return data;
    },
  };
})();
