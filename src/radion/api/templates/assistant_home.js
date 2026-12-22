(() => {
  "use strict";

  const DATA = window.RADION_ASSISTANT || {};
  const studies = Array.isArray(DATA.studies) ? DATA.studies : [];
  const runs = Array.isArray(DATA.runs) ? DATA.runs : [];
  const byId = id => document.getElementById(id);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  const app = byId("as-app");
  if (!app) return;

  const requestEl = byId("as-request");
  const cccBody = byId("as-ccc-body");
  const sendBtn = byId("as-send-btn");
  const statusEl = byId("as-composer-status");
  const contextEl = byId("as-context");
  const modelBtn = byId("as-model-btn");
  const modelName = byId("as-model-name");

  const state = {
    studyUid: "",
    protocol: "",
    model: { agent: "scripted", provider: "", model: "", label: "Scripted read" },
    sending: false,
  };

  function esc(value) {
    return String(value == null ? "" : value).replace(/[&<>"']/g, ch => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[ch]));
  }

  const ICONS = {
    x: '<svg aria-hidden="true" width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M18 6 6 18M6 6l12 12"/></svg>',
    search: '<svg aria-hidden="true" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.4-3.4"/></svg>',
    list: '<svg aria-hidden="true" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M8 6h13M8 12h13M8 18h13M3.5 6h.01M3.5 12h.01M3.5 18h.01"/></svg>',
    message: '<svg aria-hidden="true" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 11.5a8 8 0 0 1-8.5 8H4l2.4-4.2A8.5 8.5 0 1 1 21 11.5Z"/></svg>',
    "file-text": '<svg aria-hidden="true" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8Z"/><path d="M14 3v5h5M9 13h6M9 17h4"/></svg>',
    sliders: '<svg aria-hidden="true" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 6h10M18 6h2M4 12h2M10 12h10M4 18h10M18 18h2"/><circle cx="16" cy="6" r="2"/><circle cx="8" cy="12" r="2"/><circle cx="16" cy="18" r="2"/></svg>',
    chart: '<svg aria-hidden="true" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 19V11M10 19V5M16 19v-8M3 19h18"/></svg>',
    database: '<svg aria-hidden="true" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/></svg>',
    sparkles: '<svg aria-hidden="true" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l1.7 5 4.8 1.5-4.8 1.5L12 16l-1.7-5L5.5 9.5 10.3 8z"/><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z"/></svg>',
    folder: '<svg aria-hidden="true" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z"/></svg>',
  };

  // -- small helpers -----------------------------------------------------
  function toast(message, tone) {
    const host = byId("as-toasts");
    if (!host) return;
    while (host.children.length >= 3) host.removeChild(host.firstElementChild);
    const node = document.createElement("div");
    node.className = "as-toast";
    if (tone) node.dataset.tone = tone;
    node.textContent = message;
    host.appendChild(node);
    window.setTimeout(() => {
      node.setAttribute("data-leaving", "");
      window.setTimeout(() => node.remove(), 240);
    }, 3200);
  }

  function setStatus(message, tone) {
    if (!statusEl) return;
    statusEl.textContent = message || "";
    if (tone) statusEl.dataset.tone = tone;
    else delete statusEl.dataset.tone;
  }

  function studyByUid(uid) {
    return studies.find(study => study.uid === uid) || null;
  }

  function wireRoving(menu) {
    if (!menu) return;
    menu.addEventListener("keydown", event => {
      if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) return;
      const items = Array.from(menu.querySelectorAll("button:not([disabled]), a[href]"))
        .filter(el => el.getClientRects().length > 0 && el.getAttribute("aria-disabled") !== "true");
      if (!items.length) return;
      event.preventDefault();
      event.stopPropagation();
      let index = items.indexOf(document.activeElement);
      if (event.key === "Home") index = 0;
      else if (event.key === "End") index = items.length - 1;
      else if (event.key === "ArrowDown") index = (index + 1) % items.length;
      else index = (index - 1 + items.length) % items.length;
      items[index].focus();
    });
  }

  // -- popover menus (anchors) -------------------------------------------
  let openPopup = null;

  function closePopup() {
    if (!openPopup) return;
    openPopup.menu.hidden = true;
    openPopup.btn.setAttribute("aria-expanded", "false");
    openPopup = null;
  }

  function openPopupMenu(btn, menu) {
    if (!btn || !menu) return;
    closePopup();
    closeComposerMenu();
    setGuide(false);
    menu.hidden = false;
    btn.setAttribute("aria-expanded", "true");
    openPopup = { btn, menu };
    menu.tabIndex = -1;
    menu.focus({ preventScroll: true });
  }

  function togglePopup(btn, menu) {
    if (openPopup && openPopup.menu === menu) {
      closePopup();
      return;
    }
    openPopupMenu(btn, menu);
  }

  [[byId("as-ws-btn"), byId("as-ws-menu")],
   [byId("as-user-btn"), byId("as-user-menu")],
   [byId("as-study-btn"), byId("as-study-menu")],
   [byId("as-apps-btn"), byId("as-apps-menu")]].forEach(([btn, menu]) => {
    if (!btn || !menu) return;
    wireRoving(menu);
    btn.addEventListener("click", event => {
      event.stopPropagation();
      togglePopup(btn, menu);
    });
  });

  // -- composer menus ----------------------------------------------------
  const menus = {
    add: { menu: byId("as-add-menu"), btn: byId("as-add-btn") },
    model: { menu: byId("as-model-menu"), btn: modelBtn },
    protocol: { menu: byId("as-protocol-menu"), btn: null },
    approval: { menu: byId("as-approval-menu"), btn: byId("as-approval-btn") },
  };
  let openComposer = null;

  function closeComposerMenu() {
    Object.values(menus).forEach(({ menu, btn }) => {
      if (!menu) return;
      menu.dataset.open = "false";
      menu.inert = true;
      if (btn) btn.setAttribute("aria-expanded", "false");
    });
    openComposer = null;
  }

  function openComposerMenu(name) {
    const item = menus[name];
    if (!item || !item.menu) return;
    closeComposerMenu();
    closePopup();
    setGuide(false);
    item.menu.dataset.open = "true";
    item.menu.inert = false;
    if (item.btn) item.btn.setAttribute("aria-expanded", "true");
    openComposer = name;
    const panel = item.menu.querySelector(".ui-ccc__menu-panel");
    if (panel) panel.focus({ preventScroll: true });
  }

  Object.values(menus).forEach(({ menu }) => {
    if (menu) wireRoving(menu);
  });

  function bindComposerTrigger(btn, name) {
    if (!btn) return;
    btn.addEventListener("click", () => {
      if (openComposer === name) {
        closeComposerMenu();
        return;
      }
      openComposerMenu(name);
    });
  }
  bindComposerTrigger(menus.add.btn, "add");
  bindComposerTrigger(menus.model.btn, "model");
  bindComposerTrigger(menus.approval.btn, "approval");

  $$("[data-add-action]").forEach(btn => {
    btn.addEventListener("click", () => {
      const action = btn.dataset.addAction;
      if (action === "study") {
        openPopupMenu(byId("as-study-btn"), byId("as-study-menu"));
      } else if (action === "protocol") {
        openComposerMenu("protocol");
      } else if (action === "model") {
        openComposerMenu("model");
      } else if (action === "permissions") {
        openComposerMenu("approval");
      }
    });
  });

  // -- context pills -----------------------------------------------------
  function pill(kind, text, onClear) {
    const wrap = document.createElement("span");
    wrap.className = "as-pill";
    wrap.dataset.kind = kind;
    const label = document.createElement("span");
    label.textContent = text;
    wrap.appendChild(label);
    const clear = document.createElement("button");
    clear.type = "button";
    clear.setAttribute("aria-label", "Remove " + kind);
    clear.innerHTML = ICONS.x;
    clear.addEventListener("click", onClear);
    wrap.appendChild(clear);
    return wrap;
  }

  function renderContext() {
    if (!contextEl) return;
    contextEl.textContent = "";
    const study = studyByUid(state.studyUid);
    if (study) {
      contextEl.appendChild(pill("study", "Study: " + study.label, () => {
        clearStudy();
        requestEl.focus();
      }));
    }
    if (state.protocol) {
      contextEl.appendChild(pill("protocol", "Protocol: " + state.protocol, () => {
        selectProtocol("");
        requestEl.focus();
      }));
    }
  }

  function clearStudy() {
    state.studyUid = "";
    $$("[data-select-study]").forEach(el => { el.dataset.selected = "false"; });
    $$("[data-study-option]").forEach(el => { el.setAttribute("aria-checked", "false"); });
    const label = byId("as-study-label");
    if (label) label.textContent = "Work in a study";
    const btn = byId("as-study-btn");
    if (btn) {
      btn.dataset.selected = "false";
      btn.title = "Choose a study to work in";
    }
    renderContext();
    renderStudyPane();
  }

  function selectStudy(uid) {
    const study = studyByUid(uid);
    if (!study) return;
    state.studyUid = uid;
    $$("[data-select-study]").forEach(el => {
      el.dataset.selected = el.dataset.selectStudy === uid ? "true" : "false";
    });
    $$("[data-study-option]").forEach(el => {
      el.setAttribute("aria-checked", el.dataset.studyOption === uid ? "true" : "false");
    });
    const label = byId("as-study-label");
    if (label) label.textContent = study.label;
    const btn = byId("as-study-btn");
    if (btn) {
      btn.dataset.selected = "true";
      btn.title = "Study: " + study.label;
    }
    const sidebarRow = document.querySelector('.ui-as-side [data-select-study="' + String(uid).replace(/["\\]/g, "\\$&") + '"]');
    if (sidebarRow) {
      const chats = sidebarRow.closest(".ui-as-chat-folder__chats");
      if (chats && chats.hidden) {
        chats.hidden = false;
        const folder = chats.previousElementSibling && chats.previousElementSibling.querySelector(".ui-as-chat-folder");
        if (folder) folder.setAttribute("aria-expanded", "true");
      }
    }
    renderContext();
    renderStudyPane();
    closePopup();
    if (window.innerWidth <= 900) app.removeAttribute("data-drawer");
  }

  $$("[data-select-study]").forEach(btn => {
    btn.addEventListener("click", () => {
      selectStudy(btn.dataset.selectStudy);
      if (btn.classList.contains("ui-asw__source") && window.innerWidth <= 900) setPanel(false);
    });
  });

  $$("[data-study-option]").forEach(btn => {
    btn.addEventListener("click", () => {
      selectStudy(btn.dataset.studyOption);
      if (requestEl) requestEl.focus();
    });
  });

  // -- protocol selection -------------------------------------------------
  function selectProtocol(name) {
    state.protocol = name || "";
    $$("[data-protocol-option]").forEach(el => {
      const on = (el.dataset.protocolOption || "") === state.protocol;
      if (el.classList.contains("ui-ccc__option")) {
        el.setAttribute("aria-selected", on ? "true" : "false");
        if (on) el.dataset.checked = "";
        else el.removeAttribute("data-checked");
      } else {
        el.dataset.selected = on ? "true" : "false";
      }
    });
    renderContext();
    if (openComposer === "protocol") closeComposerMenu();
  }

  $$("[data-protocol-option]").forEach(el => {
    el.addEventListener("click", () => {
      if (el.disabled || el.getAttribute("aria-disabled") === "true") return;
      selectProtocol(el.dataset.protocolOption || "");
    });
  });

  // -- model selection ----------------------------------------------------
  function applyModel(btn) {
    if (!btn || btn.disabled || btn.getAttribute("aria-disabled") === "true") return;
    const agent = btn.dataset.agent === "runner" ? "runner" : "scripted";
    state.model = agent === "scripted"
      ? { agent: "scripted", provider: "", model: "", label: "Scripted read" }
      : { agent: "runner", provider: btn.dataset.provider || "", model: btn.dataset.model || "", label: btn.dataset.label || btn.dataset.model || "Model" };
    $$("#as-model-menu [data-agent]").forEach(el => {
      const on = el === btn;
      el.setAttribute("aria-selected", on ? "true" : "false");
      if (on) el.dataset.checked = "";
      else el.removeAttribute("data-checked");
    });
    if (modelName) {
      modelName.textContent = state.model.label;
      modelName.title = state.model.label;
    }
  }

  $$("#as-model-menu [data-agent]").forEach(btn => {
    btn.addEventListener("click", () => {
      applyModel(btn);
      closeComposerMenu();
      if (modelBtn) modelBtn.focus();
    });
  });

  // -- composer field, autosize and submission ---------------------------
  function autosize() {
    if (!requestEl) return;
    requestEl.style.height = "auto";
    const height = Math.max(40, Math.min(requestEl.scrollHeight || 40, 180));
    requestEl.style.height = height + "px";
    if (cccBody) cccBody.style.setProperty("--ui-ccc-lines", String(Math.max(2, Math.round(height / 20))));
  }

  function syncSend() {
    if (!sendBtn || !requestEl) return;
    sendBtn.disabled = state.sending || !requestEl.value.trim();
  }

  if (requestEl) {
    requestEl.addEventListener("input", () => {
      autosize();
      syncSend();
      if (statusEl && statusEl.textContent) setStatus("");
    });
    requestEl.addEventListener("keydown", event => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        if (!state.sending && requestEl.value.trim()) submitRun();
      }
    });
  }

  if (sendBtn) sendBtn.addEventListener("click", () => submitRun());

  async function submitRun() {
    if (state.sending || !requestEl) return;
    const text = requestEl.value.trim();
    if (!text) return;
    const study = studyByUid(state.studyUid);
    if (!study) {
      if (!studies.length) {
        setStatus("No studies yet. Add a study in the Worklist, then start a read.", "error");
        toast("No studies yet. Add one in the Worklist.", "error");
      } else {
        setStatus("Pick a study to work in first.", "error");
        toast("Pick a study to work in first.", "error");
        openPopupMenu(byId("as-study-btn"), byId("as-study-menu"));
      }
      return;
    }
    state.sending = true;
    syncSend();
    requestEl.setAttribute("aria-busy", "true");
    setStatus("Starting run…", "");
    const payload = { agent: state.model.agent, request: text };
    if (state.model.agent === "runner") {
      if (state.model.provider) payload.provider = state.model.provider;
      if (state.model.model) payload.model = state.model.model;
    }
    if (state.protocol) payload.protocol = state.protocol;
    const headers = { "Content-Type": "application/json" };
    const reviewer = window.radionReviewer ? window.radionReviewer() : "";
    if (reviewer) headers["X-Radion-Reviewer"] = reviewer;
    const options = { method: "POST", headers, body: JSON.stringify(payload) };
    if (typeof AbortSignal !== "undefined" && AbortSignal.timeout) {
      options.signal = AbortSignal.timeout(30000);
    }
    try {
      const response = await fetch(`/ui/studies/${encodeURIComponent(study.uid)}/runs`, options);
      const body = await response.json().catch(() => null);
      if (!response.ok) {
        const detail = body && body.detail;
        let message = `Request failed (${response.status})`;
        if (typeof detail === "string") message = detail;
        else if (detail && typeof detail === "object") message = detail.message || detail.code || message;
        throw new Error(message);
      }
      const runId = body && body.run_id;
      setStatus(runId ? `Run ${runId} started. Opening it now…` : "Run started. Opening it now…", "ok");
      toast("Run started. Opening agent runs…", "ok");
      window.location.assign(`/agent-runs?run_id=${encodeURIComponent(runId || "")}`);
    } catch (error) {
      state.sending = false;
      requestEl.removeAttribute("aria-busy");
      syncSend();
      const message = (error && error.message) || "Could not start the run.";
      setStatus(message, "error");
      toast(message, "error");
    }
  }

  // -- suggestion chips and new chat -------------------------------------
  $$("[data-chip]").forEach(btn => {
    btn.addEventListener("click", () => {
      const chip = btn.dataset.chip;
      if (chip === "search") {
        openPalette();
      } else if (chip === "read") {
        if (requestEl) {
          if (!requestEl.value.trim()) requestEl.value = "Full systematic read";
          autosize();
          syncSend();
          setStatus("");
          requestEl.focus();
        }
      } else if (chip === "protocol") {
        openComposerMenu("protocol");
      }
    });
  });

  const newChatBtn = byId("as-new-chat");
  if (newChatBtn) {
    newChatBtn.addEventListener("click", () => {
      if (requestEl) {
        requestEl.value = "";
        autosize();
      }
      syncSend();
      setStatus("");
      clearStudy();
      selectProtocol("");
      const scripted = document.querySelector('#as-model-menu [data-agent="scripted"]');
      if (scripted) applyModel(scripted);
      closePopup();
      closeComposerMenu();
      setGuide(false);
      app.removeAttribute("data-drawer");
      if (window.innerWidth <= 900) setPanel(false);
      if (requestEl) requestEl.focus();
    });
  }

  // -- study folders in the sidebar --------------------------------------
  $$(".ui-as-chat-folder").forEach(folderBtn => {
    folderBtn.addEventListener("click", () => {
      const row = folderBtn.closest(".ui-as-chat-folder-row");
      const chats = row && row.nextElementSibling;
      if (!chats || !chats.classList.contains("ui-as-chat-folder__chats")) return;
      const expanded = folderBtn.getAttribute("aria-expanded") === "true";
      folderBtn.setAttribute("aria-expanded", expanded ? "false" : "true");
      chats.hidden = expanded;
    });
  });

  // -- workspace panel ----------------------------------------------------
  const tabWraps = $$(".ui-asw-ptab-wrap");
  let activeTab = "tools";

  function updateTabPlus() {
    const plus = byId("as-tab-new");
    if (plus) plus.hidden = tabWraps.every(wrap => !wrap.hidden);
  }

  function setActiveTab(name) {
    if (!name) {
      activeTab = null;
      tabWraps.forEach(wrap => {
        delete wrap.dataset.on;
        const tab = wrap.querySelector(".ui-asw-ptab");
        if (tab) {
          tab.setAttribute("aria-selected", "false");
          tab.tabIndex = -1;
        }
      });
      $$(".ui-asw-pane").forEach(pane => { pane.hidden = true; });
      updateTabPlus();
      return;
    }
    activeTab = name;
    tabWraps.forEach(wrap => {
      const on = wrap.dataset.tab === name && !wrap.hidden;
      if (on) wrap.dataset.on = "true";
      else delete wrap.dataset.on;
      const tab = wrap.querySelector(".ui-asw-ptab");
      if (tab) {
        tab.setAttribute("aria-selected", on ? "true" : "false");
        tab.tabIndex = on ? 0 : -1;
      }
    });
    $$(".ui-asw-pane").forEach(pane => { pane.hidden = pane.dataset.pane !== name; });
    if (name === "study") renderStudyPane();
    updateTabPlus();
  }

  tabWraps.forEach(wrap => {
    const tab = wrap.querySelector(".ui-asw-ptab");
    const close = wrap.querySelector(".ui-asw-ptab__close");
    if (tab) {
      tab.addEventListener("click", () => setActiveTab(wrap.dataset.tab));
      tab.addEventListener("keydown", event => {
        if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
        const visible = tabWraps.filter(item => !item.hidden);
        if (!visible.length) return;
        event.preventDefault();
        const index = visible.indexOf(wrap);
        const step = event.key === "ArrowRight" ? 1 : -1;
        const next = visible[(index + step + visible.length) % visible.length];
        setActiveTab(next.dataset.tab);
        const nextTab = next.querySelector(".ui-asw-ptab");
        if (nextTab) nextTab.focus();
      });
    }
    if (close) {
      close.addEventListener("click", event => {
        event.stopPropagation();
        wrap.hidden = true;
        if (activeTab === wrap.dataset.tab) {
          const next = tabWraps.find(item => !item.hidden);
          if (next) setActiveTab(next.dataset.tab);
          else {
            setActiveTab(null);
            setPanel(false);
          }
        }
        updateTabPlus();
      });
    }
  });

  const tabNew = byId("as-tab-new");
  if (tabNew) {
    tabNew.addEventListener("click", () => {
      const hidden = tabWraps.find(wrap => wrap.hidden);
      if (!hidden) return;
      hidden.hidden = false;
      setActiveTab(hidden.dataset.tab);
      const tab = hidden.querySelector(".ui-asw-ptab");
      if (tab) tab.focus();
    });
  }

  function setPanel(open) {
    app.dataset.panel = open ? "open" : "closed";
    if (open) {
      app.removeAttribute("data-drawer");
      renderStudyPane();
      updateTabPlus();
    }
  }
  byId("as-panel-open").addEventListener("click", () => setPanel(true));
  byId("as-panel-close").addEventListener("click", () => setPanel(false));
  byId("as-side-open").addEventListener("click", () => {
    app.dataset.panel = "closed";
    app.setAttribute("data-drawer", "");
  });
  byId("as-scrim").addEventListener("click", () => {
    app.removeAttribute("data-drawer");
    app.dataset.panel = "closed";
  });

  const panelSearch = byId("as-panel-search");
  if (panelSearch) {
    panelSearch.addEventListener("input", () => {
      const query = panelSearch.value.trim().toLowerCase();
      $$("#as-pane-tools [data-filter-section]").forEach(section => {
        const items = $$("[data-filter-text]", section);
        let visible = 0;
        items.forEach(item => {
          const match = !query || item.dataset.filterText.toLowerCase().includes(query);
          item.hidden = !match;
          if (match) visible += 1;
        });
        const empty = section.querySelector(".ui-asw__empty");
        if (empty) empty.hidden = visible > 0 || items.length === 0;
      });
    });
  }

  function renderStudyPane() {
    const host = byId("as-study-facts");
    if (!host) return;
    const study = studyByUid(state.studyUid);
    if (!study) {
      host.innerHTML = '<section class="ui-asw__section" aria-label="Selected study"><h3 class="ui-asw__label">Selected study</h3><p class="as-ws-empty">No study selected. Pick one from Suggested, the composer tray, or the <a href="/worklist">Worklist</a>.</p></section>';
      return;
    }
    const rows = [
      ["Description", study.label],
      ["Modality", study.modality || "Unknown"],
      ["Body region", study.region || "Unknown"],
      ["Study date", study.date || "Unknown"],
      ["Data class", study.dataClass || "Unknown"],
      ["Study UID", study.uid],
    ];
    if (study.failedTools && study.failedTools.length) {
      rows.push(["Failed tools", study.failedTools.join(", ")]);
    }
    const facts = rows.map(([key, value]) =>
      `<div class="as-ws-fact"><span>${esc(key)}</span><span>${esc(value)}</span></div>`
    ).join("");
    host.innerHTML = `
      <section class="ui-asw__section" aria-label="Selected study">
        <h3 class="ui-asw__label">Selected study</h3>
        <div class="as-ws-facts">${facts}</div>
        <div class="as-ws-actions">
          <a class="as-ws-btn" href="/studies/${encodeURIComponent(study.uid)}">Open study</a>
          <a class="as-ws-btn as-ws-btn--quiet" href="/agent-runs?study_uid=${encodeURIComponent(study.uid)}">Run page</a>
        </div>
      </section>`;
  }

  // -- news card and getting started guide -------------------------------
  const news = byId("as-news");
  if (news) {
    let dismissed = false;
    try { dismissed = localStorage.getItem("radion_news_dismissed") === "1"; } catch (e) {}
    if (dismissed) news.hidden = true;
    const close = byId("as-news-close");
    if (close) {
      close.addEventListener("click", () => {
        news.hidden = true;
        try { localStorage.setItem("radion_news_dismissed", "1"); } catch (e) {}
      });
    }
  }

  const guide = byId("as-guide");
  const guideBtn = byId("as-guide-btn");
  const guideSteps = byId("as-guide-steps");
  let guideOpen = false;

  function setGuide(open, restoreFocus) {
    if (!guide || !guideBtn || !guideSteps) return;
    guideOpen = !!open;
    if (guideOpen) guide.dataset.open = "true";
    else delete guide.dataset.open;
    guideBtn.setAttribute("aria-expanded", guideOpen ? "true" : "false");
    guideSteps.hidden = !guideOpen;
    if (!guideOpen && restoreFocus) guideBtn.focus();
  }

  if (guideBtn) {
    guideBtn.addEventListener("click", () => setGuide(!guideOpen));
  }

  // -- theme, reviewer, collapse, greeting -------------------------------
  const themeItem = byId("as-theme-item");
  const themeLabel = byId("as-theme-label");
  function syncThemeLabel() {
    if (!themeLabel) return;
    const light = document.documentElement.getAttribute("data-theme") === "light";
    themeLabel.textContent = light ? "Switch to dark theme" : "Switch to light theme";
  }
  if (themeItem) {
    themeItem.addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light";
      document.documentElement.setAttribute("data-theme", next);
      try { localStorage.setItem("radion_theme", next); } catch (e) {}
      syncThemeLabel();
      closePopup();
    });
  }
  syncThemeLabel();

  const reviewerInput = byId("radion-reviewer-input");
  function reviewerValue() {
    return (reviewerInput && reviewerInput.value.trim()) || "local.reviewer";
  }
  function initialsOf(name) {
    const parts = name.replace(/[^A-Za-z0-9]+/g, " ").trim().split(/\s+/).filter(Boolean);
    if (!parts.length) return "DR";
    if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
    return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
  }
  function applyReviewer() {
    const value = reviewerValue();
    const nameEl = byId("as-user-name");
    const initialsEl = byId("as-user-initials");
    if (nameEl) {
      nameEl.textContent = value;
      nameEl.title = value;
    }
    if (initialsEl) initialsEl.textContent = initialsOf(value);
  }
  if (reviewerInput) {
    try {
      const saved = localStorage.getItem("radion_reviewer");
      if (saved) reviewerInput.value = saved;
    } catch (e) {}
    reviewerInput.addEventListener("input", () => {
      try { localStorage.setItem("radion_reviewer", reviewerValue()); } catch (e) {}
      applyReviewer();
    });
    reviewerInput.addEventListener("change", () => {
      const value = reviewerValue();
      reviewerInput.value = value;
      try { localStorage.setItem("radion_reviewer", value); } catch (e) {}
      applyReviewer();
    });
  }
  window.radionReviewer = reviewerValue;
  applyReviewer();

  const collapseBtn = byId("as-collapse-btn");
  const mobileQuery = window.matchMedia("(max-width: 900px)");
  // The Electron window is frameless: the sidebar head is its drag handle and
  // carries the window controls, so the rail must stay expanded there.
  const electron = !!window.radionDesktop;
  let sideCollapsed = false;
  if (!electron) {
    try { sideCollapsed = localStorage.getItem("radion_side_collapsed") === "1"; } catch (e) {}
  }

  function syncCollapseState() {
    if (!collapseBtn) return;
    if (mobileQuery.matches) {
      collapseBtn.setAttribute("aria-label", "Close sidebar");
      collapseBtn.title = "Close sidebar";
      collapseBtn.setAttribute("aria-pressed", "false");
      return;
    }
    const label = sideCollapsed ? "Expand sidebar" : "Collapse sidebar";
    collapseBtn.setAttribute("aria-label", label);
    collapseBtn.title = label;
    collapseBtn.setAttribute("aria-pressed", sideCollapsed ? "true" : "false");
  }
  function applyCollapseForViewport() {
    if (mobileQuery.matches) {
      app.removeAttribute("data-collapsed");
      app.removeAttribute("data-drawer");
    } else if (sideCollapsed) {
      app.setAttribute("data-collapsed", "");
    } else {
      app.removeAttribute("data-collapsed");
    }
    syncCollapseState();
  }
  if (collapseBtn) {
    collapseBtn.addEventListener("click", () => {
      if (electron) return;
      if (mobileQuery.matches) {
        app.removeAttribute("data-drawer");
        return;
      }
      sideCollapsed = !sideCollapsed;
      try { localStorage.setItem("radion_side_collapsed", sideCollapsed ? "1" : "0"); } catch (e) {}
      if (sideCollapsed) app.setAttribute("data-collapsed", "");
      else app.removeAttribute("data-collapsed");
      syncCollapseState();
    });
  }
  if (mobileQuery.addEventListener) mobileQuery.addEventListener("change", applyCollapseForViewport);
  else if (mobileQuery.addListener) mobileQuery.addListener(applyCollapseForViewport);
  applyCollapseForViewport();

  // -- frameless Electron window chrome -----------------------------------
  if (electron) {
    document.documentElement.classList.add("is-electron");
    const wmin = byId("win-min");
    const wmax = byId("win-max");
    const wclose = byId("win-close");
    if (wmin) wmin.addEventListener("click", () => window.radionDesktop.minimize());
    if (wmax) {
      if (/Linux/i.test(navigator.platform || "")) wmax.hidden = true;
      wmax.addEventListener("click", () => window.radionDesktop.toggleMaximize());
    }
    if (wclose) wclose.addEventListener("click", () => window.radionDesktop.close());
  }

  const greeting = byId("as-greeting");
  if (greeting) {
    const hour = new Date().getHours();
    const part = hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening";
    greeting.textContent = part + "! What are we reading?";
  }
  const searchKbd = byId("as-search-kbd");
  if (searchKbd && /Mac|iPhone|iPad/i.test(navigator.platform || navigator.userAgent || "")) {
    searchKbd.textContent = "⌘K";
  }

  // -- command palette ----------------------------------------------------
  const cmd = byId("as-cmd");
  const cmdInput = byId("as-cmd-input");
  const cmdList = byId("as-cmd-list");
  const pageItems = [
    { label: "Worklist", hint: "/worklist", href: "/worklist", icon: "list" },
    { label: "Agent runs", hint: "/agent-runs", href: "/agent-runs", icon: "message" },
    { label: "New run", hint: "/agent-runs?new=1", href: "/agent-runs?new=1", icon: "sparkles" },
    { label: "Studies dashboard", hint: "/studies", href: "/studies", icon: "database" },
    { label: "Settings", hint: "/settings", href: "/settings", icon: "sliders" },
    { label: "Scorecard", hint: "/scorecard", href: "/scorecard", icon: "chart" },
  ];
  let paletteItems = [];
  let paletteIndex = 0;
  let paletteLastFocus = null;

  function buildPaletteGroups(query) {
    const needle = query.trim().toLowerCase();
    const matches = (...parts) => !needle || parts.some(part => String(part || "").toLowerCase().includes(needle));
    const groups = [];
    const pages = pageItems.filter(item => matches(item.label, item.hint));
    if (pages.length) {
      groups.push({
        label: "Pages",
        items: pages.map(item => ({ type: "link", label: item.label, hint: item.hint, href: item.href, icon: item.icon })),
      });
    }
    const studyHits = studies
      .filter(study => matches(study.label, study.uid, study.modality, study.region, study.date))
      .slice(0, needle ? 8 : 5);
    if (studyHits.length) {
      groups.push({
        label: "Studies",
        items: studyHits.map(study => ({
          type: "study",
          uid: study.uid,
          label: study.label,
          hint: [study.modality, study.date, "…" + study.uid.slice(-8)].filter(Boolean).join(" · "),
          icon: "file-text",
        })),
      });
    }
    const runHits = runs
      .filter(run => matches(run.request, run.id, run.studyLabel, run.statusLabel, run.protocol, run.agent))
      .slice(0, needle ? 8 : 5);
    if (runHits.length) {
      groups.push({
        label: "Runs",
        items: runHits.map(run => ({
          type: "link",
          label: run.request,
          hint: run.statusLabel + " · " + run.id.slice(-6),
          href: "/agent-runs?run_id=" + encodeURIComponent(run.id),
          icon: "message",
        })),
      });
    }
    return groups;
  }

  function syncPaletteSelection() {
    $$(".as-cmd-item", cmdList).forEach(el => {
      el.setAttribute("aria-selected", Number(el.dataset.index) === paletteIndex ? "true" : "false");
    });
    const active = byId("as-cmd-item-" + paletteIndex);
    if (active) active.scrollIntoView({ block: "nearest" });
    if (paletteItems.length) cmdInput.setAttribute("aria-activedescendant", "as-cmd-item-" + paletteIndex);
    else cmdInput.removeAttribute("aria-activedescendant");
  }

  function renderPalette() {
    const groups = buildPaletteGroups(cmdInput.value);
    paletteItems = [];
    let html = "";
    groups.forEach(group => {
      html += `<div class="as-cmd-group" role="presentation">${esc(group.label)}</div>`;
      group.items.forEach(item => {
        const index = paletteItems.length;
        paletteItems.push(item);
        const icon = ICONS[item.icon] || ICONS.search;
        html += `<button type="button" class="as-cmd-item" role="option" id="as-cmd-item-${index}" data-index="${index}" aria-selected="${index === paletteIndex ? "true" : "false"}">${icon}<span class="as-cmd-label">${esc(item.label)}</span><small>${esc(item.hint || "")}</small></button>`;
      });
    });
    if (!paletteItems.length) {
      html = `<p class="as-cmd-empty">Nothing matches “${esc(cmdInput.value.trim())}”.</p>`;
    }
    if (paletteIndex >= paletteItems.length) paletteIndex = Math.max(0, paletteItems.length - 1);
    cmdList.innerHTML = html;
    syncPaletteSelection();
  }

  function runPaletteItem(item) {
    if (!item) return;
    if (item.type === "study") {
      closePalette(false);
      selectStudy(item.uid);
      if (requestEl) requestEl.focus();
    } else if (item.href) {
      window.location.href = item.href;
    }
  }

  function openPalette() {
    if (!cmd || !cmdInput || !cmdList) return;
    paletteLastFocus = document.activeElement;
    closePopup();
    closeComposerMenu();
    setGuide(false);
    cmd.hidden = false;
    cmdInput.value = "";
    paletteIndex = 0;
    renderPalette();
    window.requestAnimationFrame(() => cmdInput.focus());
  }

  function closePalette(restoreFocus = true) {
    if (!cmd || cmd.hidden) return;
    cmd.hidden = true;
    if (restoreFocus && paletteLastFocus && typeof paletteLastFocus.focus === "function") {
      paletteLastFocus.focus();
    }
  }

  const searchBtn = byId("as-search-btn");
  if (searchBtn) searchBtn.addEventListener("click", openPalette);

  if (cmdInput) {
    cmdInput.addEventListener("input", () => {
      paletteIndex = 0;
      renderPalette();
    });
    cmdInput.addEventListener("keydown", event => {
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        if (!paletteItems.length) return;
        const step = event.key === "ArrowDown" ? 1 : -1;
        paletteIndex = (paletteIndex + step + paletteItems.length) % paletteItems.length;
        syncPaletteSelection();
      } else if (event.key === "Enter") {
        event.preventDefault();
        runPaletteItem(paletteItems[paletteIndex]);
      } else if (event.key === "Tab") {
        // Keep focus inside the palette while it is open.
        const focusables = [cmdInput].concat($$(".as-cmd-item", cmdList));
        if (!focusables.length) return;
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
        }
      }
    });
  }
  if (cmdList) {
    cmdList.addEventListener("click", event => {
      const itemEl = event.target.closest(".as-cmd-item");
      if (!itemEl) return;
      runPaletteItem(paletteItems[Number(itemEl.dataset.index)]);
    });
    cmdList.addEventListener("mousemove", event => {
      const itemEl = event.target.closest(".as-cmd-item");
      if (!itemEl) return;
      const index = Number(itemEl.dataset.index);
      if (Number.isInteger(index) && index !== paletteIndex) {
        paletteIndex = index;
        syncPaletteSelection();
      }
    });
  }
  if (cmd) {
    cmd.addEventListener("pointerdown", event => {
      if (event.target === cmd) closePalette();
    });
    cmd.addEventListener("keydown", event => {
      if (event.key !== "Tab") return;
      const focusables = [cmdInput].concat($$(".as-cmd-item", cmdList));
      if (!focusables.length) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    });
  }

  // -- global interactions ------------------------------------------------
  document.addEventListener("pointerdown", event => {
    const target = event.target;
    if (!(target instanceof Element)) return;
    if (openPopup) {
      const { menu, btn } = openPopup;
      if (!menu.contains(target) && !btn.contains(target)) closePopup();
    }
    if (openComposer) {
      const item = menus[openComposer];
      const insideMenu = item.menu && item.menu.contains(target);
      const insideBtn = item.btn && item.btn.contains(target);
      if (!insideMenu && !insideBtn) closeComposerMenu();
    }
    if (guideOpen && guide && !guide.contains(target)) setGuide(false);
  });

  document.addEventListener("click", event => {
    const target = event.target;
    if (!(target instanceof Element)) return;
    if (openPopup) {
      const { menu, btn } = openPopup;
      if (!menu.contains(target) && !btn.contains(target)) closePopup();
    }
  });

  document.addEventListener("keydown", event => {
    if ((event.ctrlKey || event.metaKey) && !event.altKey && event.key.toLowerCase() === "k") {
      event.preventDefault();
      if (cmd && !cmd.hidden) closePalette();
      else openPalette();
      return;
    }
    if (event.key === "Escape") {
      if (cmd && !cmd.hidden) {
        event.preventDefault();
        closePalette();
      } else if (openComposer) {
        const btn = menus[openComposer] && menus[openComposer].btn;
        closeComposerMenu();
        if (btn) btn.focus();
      } else if (openPopup) {
        const btn = openPopup.btn;
        closePopup();
        if (btn) btn.focus();
      } else if (guideOpen) {
        setGuide(false, true);
      } else if (app.hasAttribute("data-drawer")) {
        app.removeAttribute("data-drawer");
      } else if (app.dataset.panel === "open") {
        setPanel(false);
      }
    }
  });

  // -- initial paint ------------------------------------------------------
  autosize();
  syncSend();
  renderContext();
  renderStudyPane();
  setActiveTab("tools");
  updateTabPlus();
})();
