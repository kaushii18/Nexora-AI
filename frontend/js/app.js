(() => {
  "use strict";
  const { config, storage, markdown, api } = window.Nexora;
  const $ = (id) => document.getElementById(id);
  const state = storage.load();
  const activeChat = () =>
    state.conversations.find((chat) => chat.id === state.activeId);
  const viewport = $("chat-viewport");
  const messages = $("message-list");
  const input = $("message-input");
  const send = $("send-btn");
  const chatForm = $("chat-form");
  const composerDock = document.querySelector(".composer-dock");
  const scrollBottomBtn = $("scroll-bottom-btn");
  let pendingChat = null;
  let pendingStartedAt = 0;
  let loadingTimerId = null;
  let checking = false;
  let warnedAboutStorage = false;
  let closeDialog;

  function createId() {
    if (typeof crypto?.randomUUID === "function") return crypto.randomUUID();
    return `chat-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
  }

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function svgEl(tag, attrs = {}) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attrs)) {
      node.setAttribute(key, String(value));
    }
    return node;
  }

  function createAvatarIcon() {
    const svg = svgEl("svg", {
      viewBox: "0 0 32 32",
      width: 20,
      height: 20,
      fill: "none",
      "aria-hidden": "true",
    });
    svg.append(
      svgEl("path", {
        d: "M16 3.5L26.8 9.75V22.25L16 28.5L5.2 22.25V9.75L16 3.5Z",
        fill: "rgba(34, 211, 238, 0.1)",
        stroke: "#38bdf8",
        "stroke-width": "1.9",
        "stroke-linejoin": "round",
      }),
      svgEl("path", {
        d: "M11.6 20.4V11.6L20.4 20.4V11.6",
        stroke: "#f1f5f9",
        "stroke-width": "2.1",
        "stroke-linecap": "round",
        "stroke-linejoin": "round",
      }),
    );
    return svg;
  }

  function createTrashIcon() {
    const svg = svgEl("svg", {
      viewBox: "0 0 24 24",
      width: 14,
      height: 14,
      fill: "none",
      stroke: "currentColor",
      "stroke-width": "1.9",
      "stroke-linecap": "round",
      "stroke-linejoin": "round",
      "aria-hidden": "true",
    });
    svg.append(
      svgEl("path", { d: "M3 6h18" }),
      svgEl("path", { d: "M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2" }),
      svgEl("path", { d: "M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" }),
    );
    return svg;
  }

  function createCopyIcon() {
    const svg = svgEl("svg", {
      viewBox: "0 0 24 24",
      width: 13,
      height: 13,
      fill: "none",
      stroke: "currentColor",
      "stroke-width": "1.9",
      "stroke-linecap": "round",
      "stroke-linejoin": "round",
      "aria-hidden": "true",
    });
    svg.append(
      svgEl("rect", { x: 9, y: 9, width: 11, height: 11, rx: 2 }),
      svgEl("path", { d: "M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" }),
    );
    return svg;
  }

  function createAlertIcon() {
    const svg = svgEl("svg", {
      viewBox: "0 0 24 24",
      width: 18,
      height: 18,
      fill: "none",
      stroke: "currentColor",
      "stroke-width": "1.9",
      "stroke-linecap": "round",
      "stroke-linejoin": "round",
      class: "error-icon",
      "aria-hidden": "true",
    });
    svg.append(
      svgEl("circle", { cx: 12, cy: 12, r: 9 }),
      svgEl("path", { d: "M12 8v5" }),
      svgEl("path", { d: "M12 16.5h.01" }),
    );
    return svg;
  }

  function errorTitleFor(code) {
    if (!code) return "Message not sent";
    if (code === "timeout" || code === "ai_timeout" || code === "http_504")
      return "Request timed out";
    if (code === "network_error") return "Connection failed";
    if (code === "ai_connection_error") return "Could not reach AI provider";
    if (
      code === "ai_rate_limit" ||
      code === "rate_limit_exceeded" ||
      code === "http_429"
    )
      return "Rate limit reached";
    if (
      code === "ai_not_configured" ||
      code === "unsupported_ai_provider" ||
      code === "ai_unavailable" ||
      code === "provider_not_configured" ||
      code === "http_503"
    )
      return "Service unavailable";
    if (code === "ai_authentication_error") return "Authentication error";
    if (code === "ai_model_not_found") return "Model unavailable";
    if (code === "empty_reply") return "Empty response";
    if (code === "ai_invalid_response" || code === "invalid_response")
      return "Invalid response";
    if (code === "ai_bad_request" || code === "http_400" || code === "http_422")
      return "Invalid request";
    if (
      code === "ai_upstream_error" ||
      code === "ai_provider_error" ||
      code === "provider_error" ||
      code === "http_502"
    )
      return "AI provider error";
    if (code === "internal_error" || code === "http_500") return "Server error";
    return "Message not sent";
  }

  function toast(text, kind = "error") {
    const node = element("div", `toast toast--${kind}`, text);
    node.setAttribute("role", kind === "error" ? "alert" : "status");
    const dismiss = () => {
      if (node.classList.contains("is-leaving")) return;
      node.classList.add("is-leaving");
      setTimeout(() => node.remove(), 220);
    };
    node.addEventListener("click", dismiss);
    $("toast-container").append(node);
    setTimeout(dismiss, kind === "success" ? 3200 : 6500);
  }

  function persist() {
    if (!storage.save(state) && !warnedAboutStorage) {
      warnedAboutStorage = true;
      toast(
        "Local storage is unavailable or full. Changes may not survive a reload.",
      );
    }
  }

  function stopLoadingTimer() {
    if (loadingTimerId !== null) {
      clearInterval(loadingTimerId);
      loadingTimerId = null;
    }
  }

  function startLoadingTimer(target) {
    stopLoadingTimer();
    const update = () => {
      const elapsed = Math.max(0, (Date.now() - pendingStartedAt) / 1000);
      target.textContent = `${elapsed.toFixed(1)}s`;
    };
    update();
    loadingTimerId = setInterval(update, 200);
  }

  function historyFor(chat, excludeMessage = null) {
    return (chat?.messages ?? [])
      .filter(
        (message) =>
          message !== excludeMessage &&
          !message.failed &&
          message.content.trim(),
      )
      .slice(-config.maxHistory)
      .map(({ role, content }) => ({
        role,
        content: Array.from(content).slice(0, config.maxMessage).join(""),
      }));
  }

  function updateScrollOffset() {
    const dockHeight = composerDock?.offsetHeight || 118;
    scrollBottomBtn.style.bottom = `${dockHeight + 14}px`;
  }

  function updateComposer() {
    const length = input.value.length;
    const trimmedLength = input.value.trim().length;
    const overLimit = length > config.maxMessage;
    const busy = Boolean(pendingChat);
    const count = $("char-counter");
    count.textContent = `${length.toLocaleString()} / ${config.maxMessage.toLocaleString()}`;
    count.hidden = !length;
    count.classList.toggle("is-over-limit", overLimit);
    chatForm.classList.toggle("is-busy", busy);
    send.disabled = busy || !trimmedLength || overLimit;
    send.classList.toggle("is-loading", busy);
    send.setAttribute("aria-busy", String(busy));
    if (busy) {
      const label =
        pendingChat === activeChat()
          ? "Waiting for Nexora AI reply"
          : "Waiting for another conversation reply";
      send.setAttribute("aria-label", label);
      send.title = label;
    } else {
      send.setAttribute("aria-label", "Send message");
      send.title = overLimit ? "Message exceeds character limit" : "Send message";
    }
    input.style.height = "auto";
    if (input.scrollHeight > 0) {
      input.style.height = `${Math.min(input.scrollHeight, 180)}px`;
    }
    updateScrollOffset();
  }

  function updateScroll() {
    updateScrollOffset();
    scrollBottomBtn.hidden =
      viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight < 120;
  }

  function scrollBottom() {
    viewport.scrollTop = viewport.scrollHeight;
    updateScroll();
  }

  function conversationMeta(chat) {
    if (chat === pendingChat) return "Waiting for reply...";
    const total = chat.messages.length;
    const valid = historyFor(chat).length;
    const failedCount = chat.messages.filter((m) => m.failed).length;
    if (!total) return "Empty conversation";
    const base = `${valid} ${valid === 1 ? "message" : "messages"}`;
    return failedCount ? `${base} · ${failedCount} unsent` : base;
  }

  function renderConversations() {
    const list = $("conversation-list");
    list.replaceChildren();
    if (!state.conversations.length) {
      list.append(element("p", "conversation-empty", "No conversations yet."));
      return;
    }
    for (const chat of state.conversations) {
      const current = chat.id === state.activeId;
      const row = element(
        "div",
        `conversation-item${current ? " is-active" : ""}`,
      );
      const select = element("button", "conversation-select");
      select.type = "button";
      select.setAttribute("aria-current", current ? "true" : "false");
      select.append(
        element("span", "conversation-title", chat.title || "New Chat"),
        element("span", "conversation-meta", conversationMeta(chat)),
      );
      select.addEventListener("click", () => switchChat(chat.id));
      const remove = element("button", "conversation-delete");
      remove.type = "button";
      remove.setAttribute(
        "aria-label",
        `Delete ${chat.title || "conversation"}`,
      );
      remove.title = "Delete conversation";
      remove.append(createTrashIcon());
      remove.addEventListener("click", () => {
        if (chat === pendingChat)
          return toast("Wait for this reply before deleting the conversation.");
        confirmAction(
          "Delete this conversation? This cannot be undone.",
          () => {
            state.conversations = state.conversations.filter(
              (item) => item !== chat,
            );
            if (current) switchChat(state.conversations[0]?.id ?? null);
            else {
              persist();
              render({ scroll: false });
            }
          },
        );
      });
      row.append(select, remove);
      list.append(row);
    }
  }

  function createErrorCard(chat, message) {
    const card = element("div", "error-card");
    card.setAttribute("role", "alert");

    const top = element("div", "error-card-top");
    const content = element("div", "error-content");
    const titleRow = element("div", "error-title-row");
    titleRow.append(element("span", "error-title", errorTitleFor(message.errorCode)));
    if (message.errorCode) {
      titleRow.append(element("span", "error-code", message.errorCode));
    }
    const text =
      message.error ||
      "Request was interrupted before a reply was received.";
    content.append(titleRow, element("p", "error-message", text));
    top.append(createAlertIcon(), content);

    const actions = element("div", "error-actions");
    const busy = Boolean(pendingChat);

    const retryBtn = element("button", "error-btn", "Retry");
    retryBtn.type = "button";
    retryBtn.disabled = busy;
    retryBtn.addEventListener("click", () => {
      if (pendingChat) return;
      sendMessage(message.content, { chat, retryMessage: message });
    });

    const editBtn = element("button", "error-btn error-btn--ghost", "Edit");
    editBtn.type = "button";
    editBtn.disabled = busy;
    editBtn.addEventListener("click", () => {
      if (pendingChat) return;
      if (input.value.trim()) {
        toast("Clear your current draft before editing this message.", "error");
        input.focus();
        return;
      }
      input.value = message.content;
      chat.messages = chat.messages.filter((item) => item !== message);
      if (!chat.messages.length) chat.title = "";
      persist();
      render({ scroll: false });
      input.focus();
    });

    const dismissBtn = element("button", "error-btn error-btn--ghost", "Dismiss");
    dismissBtn.type = "button";
    dismissBtn.disabled = busy;
    dismissBtn.addEventListener("click", () => {
      if (pendingChat) return;
      chat.messages = chat.messages.filter((item) => item !== message);
      if (!chat.messages.length) chat.title = "";
      persist();
      render({ scroll: false });
    });

    actions.append(retryBtn, editBtn, dismissBtn);
    card.append(top, actions);
    return card;
  }

  function createAssistantActions(content) {
    const actions = element("div", "message-actions");
    const copyBtn = element("button", "msg-action-btn");
    copyBtn.type = "button";
    copyBtn.setAttribute("aria-label", "Copy response");
    const label = element("span", "", "Copy");
    copyBtn.append(createCopyIcon(), label);
    let resetTimer;
    copyBtn.addEventListener("click", async () => {
      const ok = await markdown.copyText(content);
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
    actions.append(copyBtn);
    return actions;
  }

  function messageRow(chat, message) {
    const assistant = message.role === "assistant";
    const row = element(
      "article",
      `message-row message-row--${message.role}${message.failed ? " is-failed" : ""}`,
    );
    if (assistant) {
      const avatar = element("span", "message-avatar");
      avatar.append(createAvatarIcon());
      row.append(avatar);
    }
    const stack = element("div", "message-stack");
    const header = element("div", "message-header");
    header.append(
      element("span", "message-sender", assistant ? "Nexora AI" : "You"),
    );
    if (message.failed)
      header.append(element("span", "message-meta-pill", "Not sent"));
    if (assistant && message.model)
      header.append(element("span", "message-meta-pill", message.model));
    const bubble = element("div", "message-bubble");
    if (assistant) bubble.append(markdown.render(message.content));
    else bubble.textContent = message.content;
    stack.append(header, bubble);
    if (assistant) {
      const sourcesSection = markdown.renderSources(message.sources);
      if (sourcesSection) stack.append(sourcesSection);
      stack.append(createAssistantActions(message.content));
    } else if (message.failed && chat) {
      stack.append(createErrorCard(chat, message));
    }
    row.append(stack);
    return row;
  }

  function render({ scroll = false } = {}) {
    stopLoadingTimer();
    const chat = activeChat();
    const turns = chat?.messages ?? [];
    const waiting = Boolean(chat && chat === pendingChat);
    const count = historyFor(chat).length;
    const contextBar = $("context-bar");
    $("active-chat-title").textContent = chat?.title || "New Chat";
    $("clear-chat-btn").disabled = !turns.length || waiting;
    $("welcome-screen").hidden = Boolean(turns.length);
    contextBar.hidden = !turns.length;
    contextBar.classList.toggle(
      "is-near-limit",
      count >= Math.floor(config.maxHistory * 0.8),
    );
    $("context-text").textContent =
      `Context: ${count} / ${config.maxHistory} messages`;
    $("context-bar-fill").style.width = `${Math.min(100, (100 * count) / config.maxHistory)}%`;
    messages.replaceChildren(...turns.map((turn) => messageRow(chat, turn)));
    if (waiting) {
      const row = element("article", "message-row message-row--assistant");
      const avatar = element("span", "message-avatar");
      avatar.append(createAvatarIcon());
      const stack = element("div", "message-stack");
      const header = element("div", "message-header");
      header.append(element("span", "message-sender", "Nexora AI"));
      const bubble = element("div", "message-bubble loading-bubble");
      bubble.setAttribute("role", "status");
      bubble.setAttribute("aria-live", "polite");
      const wave = element("div", "typing-wave");
      wave.setAttribute("aria-hidden", "true");
      wave.append(element("span", ""), element("span", ""), element("span", ""));
      const loadingText = element("span", "loading-text", "Thinking...");
      const timer = element("span", "loading-timer", "0.0s");
      bubble.append(wave, loadingText, timer);
      stack.append(header, bubble);
      row.append(avatar, stack);
      messages.append(row);
      startLoadingTimer(timer);
    }
    renderConversations();
    updateComposer();
    if (scroll) scrollBottom();
    else updateScroll();
  }

  function sidebar(open) {
    $("sidebar").classList.toggle("is-open", open);
    $("sidebar-backdrop").hidden = !open;
    $("mobile-menu-btn").setAttribute("aria-expanded", String(open));
  }

  function switchChat(id) {
    const changed = state.activeId !== id;
    state.activeId = id;
    if (changed) input.value = "";
    sidebar(false);
    persist();
    render({ scroll: true });
    input.focus();
  }

  async function sendMessage(rawContent, { chat = null, retryMessage = null } = {}) {
    const content = rawContent.trim();
    if (!content || pendingChat || content.length > config.maxMessage) return;

    let targetChat = chat || activeChat();
    if (!targetChat) {
      targetChat = {
        id: createId(),
        title: "",
        messages: [],
        updatedAt: new Date().toISOString(),
      };
      state.conversations.unshift(targetChat);
      state.activeId = targetChat.id;
    }

    targetChat.title ||= content.replace(/\s+/g, " ").slice(0, 64);
    targetChat.updatedAt = new Date().toISOString();

    const history = historyFor(targetChat, retryMessage);
    const { systemPrompt, temperature, maxOutputTokens } = state.settings;
    const payload = { message: content, history };
    if (systemPrompt.trim()) payload.system_prompt = systemPrompt.trim();
    if (temperature !== null) payload.temperature = temperature;
    if (maxOutputTokens !== null) payload.max_output_tokens = maxOutputTokens;

    let user = retryMessage;
    if (user) {
      // Move retried message to the end so chronological order matches the request.
      targetChat.messages = targetChat.messages.filter((item) => item !== user);
      user.content = content;
      delete user.error;
      delete user.errorCode;
    } else {
      user = { role: "user", content };
      input.value = "";
    }

    // Mark as failed while persisting so a mid-request reload flags it as interrupted.
    user.failed = true;
    targetChat.messages.push(user);
    pendingChat = targetChat;
    pendingStartedAt = Date.now();
    persist();
    user.failed = false;
    render({ scroll: targetChat === activeChat() });

    try {
      const result = await api.chat(payload);
      user.failed = false;
      const assistantMessage = {
        role: "assistant",
        content: result.reply,
        model: result.model,
      };
      const sources = storage.normalizeSources(result.sources);
      if (sources.length) assistantMessage.sources = sources;
      targetChat.messages.push(assistantMessage);
      targetChat.updatedAt = new Date().toISOString();
      if ($("health-card").dataset.state === "offline") {
        const metadata = [result.provider, result.model]
          .filter(Boolean)
          .join(" · ");
        setHealth("online", "API online", "Connected", metadata, result.model);
      }
    } catch (error) {
      user.failed = true;
      user.error =
        error?.message || "Could not get a response. Please try again.";
      user.errorCode = error?.code || null;
      if (error?.code === "network_error") {
        setHealth("offline", "API unavailable", "Offline");
      } else if (error?.status === 503) {
        refreshHealth();
      }
      toast(user.error, "error");
    } finally {
      stopLoadingTimer();
      const shouldScroll = targetChat === activeChat();
      pendingChat = null;
      persist();
      render({ scroll: shouldScroll });
    }
  }

  function submit(event) {
    event.preventDefault();
    if (input.value.length > config.maxMessage) {
      toast(
        `Message exceeds the ${config.maxMessage.toLocaleString()} character limit.`,
      );
      return;
    }
    sendMessage(input.value);
  }

  function setHealth(
    stateName,
    label,
    connection,
    metadata = "Model unavailable",
    model = "Gemini",
  ) {
    $("health-card").dataset.state = $("connection-pill").dataset.state =
      stateName;
    $("health-status-label").textContent = label;
    $("connection-pill-text").textContent = connection;
    $("health-model-label").textContent = metadata;
    $("model-badge-text").textContent = model;
  }

  async function refreshHealth() {
    if (checking) return;
    checking = $("health-refresh-btn").disabled = true;
    $("health-refresh-btn").classList.add("is-spinning");
    setHealth("checking", "Checking API...", "Connecting");
    try {
      const { status, configured, provider, model } = await api.health();
      if (status !== "ok" || typeof configured !== "boolean")
        throw new Error("Unexpected health response.");
      const metadata = [provider, model].filter(Boolean).join(" · ");
      if (configured)
        setHealth("online", "API online", "Connected", metadata, model);
      else
        setHealth(
          "warning",
          "Provider not configured",
          "Not configured",
          metadata,
          model,
        );
    } catch {
      setHealth("offline", "API unavailable", "Offline");
    } finally {
      checking = $("health-refresh-btn").disabled = false;
      $("health-refresh-btn").classList.remove("is-spinning");
    }
  }

  function openDialog(id, focusId) {
    closeDialog?.();
    const dialog = $(id);
    const previous = document.activeElement;
    dialog.hidden = false;
    closeDialog = () => {
      dialog.hidden = true;
      closeDialog = undefined;
      previous?.focus();
    };
    $(focusId).focus();
  }

  function confirmAction(text, action) {
    $("confirm-description").textContent = text;
    $("confirm-ok-btn").onclick = () => {
      closeDialog?.();
      action();
    };
    openDialog("confirm-modal", "confirm-cancel-btn");
  }

  const systemInput = $("setting-system-prompt");
  const temperatureEnabled = $("setting-temperature-enabled");
  const temperatureInput = $("setting-temperature");
  const tokensInput = $("setting-max-tokens");

  function refreshSettingsFields() {
    $("prompt-char-counter").textContent =
      `${systemInput.value.length.toLocaleString()} / ${config.maxSystemPrompt.toLocaleString()}`;
    temperatureInput.disabled = !temperatureEnabled.checked;
    $("setting-temperature-value").textContent = temperatureEnabled.checked
      ? Number(temperatureInput.value).toFixed(1)
      : "Default";
  }

  function fillSettings(settings) {
    systemInput.value = settings.systemPrompt;
    temperatureEnabled.checked = settings.temperature !== null;
    temperatureInput.value = settings.temperature ?? 0.7;
    tokensInput.value = settings.maxOutputTokens ?? "";
    refreshSettingsFields();
  }

  chatForm.addEventListener("submit", submit);
  input.addEventListener("input", updateComposer);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!send.disabled) chatForm.requestSubmit();
    }
  });
  $("new-chat-btn").addEventListener("click", () => switchChat(null));
  $("clear-chat-btn").addEventListener("click", () => {
    const chat = activeChat();
    if (!chat || pendingChat === chat) return;
    confirmAction("Clear all messages in this conversation?", () => {
      chat.messages = [];
      chat.title = "";
      chat.updatedAt = new Date().toISOString();
      persist();
      render({ scroll: true });
    });
  });
  $("health-refresh-btn").addEventListener("click", refreshHealth);
  $("mobile-menu-btn").addEventListener("click", () =>
    sidebar($("sidebar-backdrop").hidden),
  );
  for (const id of ["sidebar-backdrop", "sidebar-close-btn"])
    $(id).addEventListener("click", () => sidebar(false));
  scrollBottomBtn.addEventListener("click", scrollBottom);
  viewport.addEventListener("scroll", updateScroll, { passive: true });
  document.querySelectorAll("[data-prompt]").forEach((button) =>
    button.addEventListener("click", () => {
      input.value = button.dataset.prompt;
      updateComposer();
      input.focus();
    }),
  );

  $("settings-btn").addEventListener("click", () => {
    fillSettings(state.settings);
    openDialog("settings-modal", "setting-system-prompt");
  });
  for (const id of [
    "settings-backdrop",
    "settings-close-btn",
    "settings-cancel-btn",
    "confirm-backdrop",
    "confirm-cancel-btn",
  ]) {
    $(id).addEventListener("click", () => closeDialog?.());
  }
  $("settings-reset-btn").addEventListener("click", () =>
    fillSettings(config.defaultSettings),
  );
  systemInput.addEventListener("input", refreshSettingsFields);
  temperatureEnabled.addEventListener("change", refreshSettingsFields);
  temperatureInput.addEventListener("input", refreshSettingsFields);
  $("settings-form").addEventListener("submit", (event) => {
    event.preventDefault();
    if (!tokensInput.reportValidity()) return;
    const rawTokens = tokensInput.value.trim();
    const parsedTokens = rawTokens ? Number(rawTokens) : null;
    state.settings = {
      systemPrompt: systemInput.value.trim(),
      temperature: temperatureEnabled.checked
        ? Number(temperatureInput.value)
        : null,
      maxOutputTokens:
        parsedTokens !== null && Number.isInteger(parsedTokens)
          ? parsedTokens
          : null,
    };
    persist();
    closeDialog?.();
    toast("Parameters saved.", "success");
  });
  document.addEventListener("keydown", (event) => {
    if (closeDialog) {
      if (event.key === "Escape") closeDialog();
      if (event.key === "Tab") {
        const dialog = document.querySelector(".modal:not([hidden])");
        const controls = dialog?.querySelectorAll(
          "button:not(:disabled), textarea:not(:disabled), input:not(:disabled)",
        );
        if (!controls?.length) return;
        const first = controls[0];
        const last = controls[controls.length - 1];
        const active = document.activeElement;
        if (!dialog.contains(active)) {
          event.preventDefault();
          (event.shiftKey ? last : first).focus();
        } else if (event.shiftKey ? active === first : active === last) {
          event.preventDefault();
          (event.shiftKey ? last : first).focus();
        }
      }
      return;
    }
    if (event.key === "Escape") sidebar(false);
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      switchChat(null);
    }
  });
  window.addEventListener("resize", () => {
    updateComposer();
    updateScroll();
  });

  render({ scroll: true });
  refreshHealth();
})();
