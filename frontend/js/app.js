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
  let pendingChat = null;
  let checking = false;
  let warnedAboutStorage = false;
  let closeDialog;

  function element(tag, className, text) {
    const node = document.createElement(tag);
    node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function toast(text, kind = "error") {
    const node = element("div", `toast toast--${kind}`, text);
    $("toast-container").append(node);
    setTimeout(() => node.remove(), 6500);
  }

  function persist() {
    if (!storage.save(state) && !warnedAboutStorage) {
      warnedAboutStorage = true;
      toast(
        "Local storage is unavailable or full. Changes may not survive a reload.",
      );
    }
  }

  function historyFor(chat) {
    return (chat?.messages ?? [])
      .filter((message) => !message.failed && message.content.trim())
      .slice(-config.maxHistory)
      .map(({ role, content }) => ({
        role,
        content: Array.from(content).slice(0, config.maxMessage).join(""),
      }));
  }

  function updateComposer() {
    const length = input.value.length;
    const count = $("char-counter");
    count.textContent = `${length.toLocaleString()} / ${config.maxMessage.toLocaleString()}`;
    count.hidden = !length;
    send.disabled =
      Boolean(pendingChat) || !input.value.trim() || length > config.maxMessage;
    send.classList.toggle("is-loading", Boolean(pendingChat));
    send.setAttribute("aria-busy", String(Boolean(pendingChat)));
    input.style.height = "auto";
    input.style.height = `${input.scrollHeight}px`;
  }

  function updateScroll() {
    $("scroll-bottom-btn").hidden =
      viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight < 120;
  }

  function scrollBottom() {
    viewport.scrollTop = viewport.scrollHeight;
    updateScroll();
  }

  function renderConversations() {
    const list = $("conversation-list");
    list.replaceChildren();
    if (!state.conversations.length)
      list.append(element("p", "conversation-empty", "No conversations yet."));
    for (const chat of state.conversations) {
      const current = chat.id === state.activeId;
      const row = element(
        "div",
        `conversation-item${current ? " is-active" : ""}`,
      );
      const select = element("button", "conversation-select");
      select.type = "button";
      select.setAttribute("aria-current", String(current));
      select.append(
        element("span", "conversation-title", chat.title || "New Chat"),
      );
      select.addEventListener("click", () => switchChat(chat.id));
      const remove = element("button", "conversation-delete", "×");
      remove.type = "button";
      remove.setAttribute(
        "aria-label",
        `Delete ${chat.title || "conversation"}`,
      );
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
              render();
            }
          },
        );
      });
      row.append(select, remove);
      list.append(row);
    }
  }

  function messageRow(message) {
    const assistant = message.role === "assistant";
    const row = element(
      "article",
      `message-row message-row--${message.role}${message.failed ? " is-failed" : ""}`,
    );
    if (assistant) row.append(element("span", "message-avatar", "N"));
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
    row.append(stack);
    return row;
  }

  function render() {
    const chat = activeChat();
    const turns = chat?.messages ?? [];
    const waiting = Boolean(chat && chat === pendingChat);
    const count = historyFor(chat).length;
    $("active-chat-title").textContent = chat?.title || "New Chat";
    $("clear-chat-btn").disabled = !turns.length || waiting;
    $("welcome-screen").hidden = Boolean(turns.length);
    $("context-bar").hidden = !turns.length;
    $("context-text").textContent =
      `Context: ${count} / ${config.maxHistory} messages`;
    $("context-bar-fill").style.width = `${(100 * count) / config.maxHistory}%`;
    messages.replaceChildren(...turns.map(messageRow));
    if (waiting) {
      const row = messageRow({ role: "assistant", content: "" });
      const wave = element("div", "typing-wave");
      wave.setAttribute("aria-hidden", "true");
      wave.append(
        element("span", ""),
        element("span", ""),
        element("span", ""),
      );
      row
        .querySelector(".message-bubble")
        .replaceChildren(
          element("span", "sr-only", "Waiting for a reply"),
          wave,
        );
      messages.append(row);
    }
    renderConversations();
    updateComposer();
    scrollBottom();
  }

  function sidebar(open) {
    $("sidebar").classList.toggle("is-open", open);
    $("sidebar-backdrop").hidden = !open;
    $("mobile-menu-btn").setAttribute("aria-expanded", String(open));
  }

  function switchChat(id) {
    state.activeId = id;
    input.value = "";
    sidebar(false);
    persist();
    render();
    input.focus();
  }

  async function submit(event) {
    event.preventDefault();
    const content = input.value.trim();
    if (!content || pendingChat || input.value.length > config.maxMessage)
      return;
    let chat = activeChat();
    if (!chat) {
      chat = { id: crypto.randomUUID(), title: "", messages: [] };
      state.conversations.unshift(chat);
      state.activeId = chat.id;
    }
    chat.title ||= content.replace(/\s+/g, " ").slice(0, 64);
    const { systemPrompt, temperature, maxOutputTokens } = state.settings;
    const payload = { message: content, history: historyFor(chat) };
    if (systemPrompt.trim()) payload.system_prompt = systemPrompt.trim();
    if (temperature !== null) payload.temperature = temperature;
    if (maxOutputTokens !== null) payload.max_output_tokens = maxOutputTokens;
    // Treat an interrupted submission as failed if the page is reloaded mid-request.
    const user = { role: "user", content, failed: true };
    chat.messages.push(user);
    pendingChat = chat;
    input.value = "";
    persist();
    user.failed = false;
    render();
    try {
      const result = await api.chat(payload);
      chat.messages.push({
        role: "assistant",
        content: result.reply,
        model: result.model,
      });
    } catch (error) {
      user.failed = true;
      if (chat === activeChat() && !input.value) input.value = content;
      toast(error.message);
    } finally {
      pendingChat = null;
      persist();
      render();
    }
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

  $("chat-form").addEventListener("submit", submit);
  input.addEventListener("input", updateComposer);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!send.disabled) $("chat-form").requestSubmit();
    }
  });
  $("new-chat-btn").addEventListener("click", () => switchChat(null));
  $("clear-chat-btn").addEventListener("click", () => {
    const chat = activeChat();
    if (!chat || pendingChat === chat) return;
    confirmAction("Clear all messages in this conversation?", () => {
      chat.messages = [];
      chat.title = "";
      persist();
      render();
    });
  });
  $("health-refresh-btn").addEventListener("click", refreshHealth);
  $("mobile-menu-btn").addEventListener("click", () =>
    sidebar($("sidebar-backdrop").hidden),
  );
  for (const id of ["sidebar-backdrop", "sidebar-close-btn"])
    $(id).addEventListener("click", () => sidebar(false));
  $("scroll-bottom-btn").addEventListener("click", scrollBottom);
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
    state.settings = {
      systemPrompt: systemInput.value.trim(),
      temperature: temperatureEnabled.checked
        ? Number(temperatureInput.value)
        : null,
      maxOutputTokens: tokensInput.value ? tokensInput.valueAsNumber : null,
    };
    persist();
    closeDialog?.();
  });
  document.addEventListener("keydown", (event) => {
    if (closeDialog) {
      if (event.key === "Escape") closeDialog();
      if (event.key === "Tab") {
        const dialog = document.querySelector(".modal:not([hidden])");
        const controls = dialog.querySelectorAll(
          "button:not(:disabled), textarea:not(:disabled), input:not(:disabled)",
        );
        const first = controls[0];
        const last = controls[controls.length - 1];
        if (
          event.shiftKey
            ? document.activeElement === first
            : document.activeElement === last
        ) {
          event.preventDefault();
          (event.shiftKey ? last : first)?.focus();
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

  render();
  refreshHealth();
})();
