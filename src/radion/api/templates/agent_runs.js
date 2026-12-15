(() => {
  const byId = id => document.getElementById(id);
  const runId = byId('run-workspace').dataset.runId;
  const workspaceStatus = byId('workspace-status');
  const detail = byId('run-detail');
  const form = byId('start-run');
  const evidence = byId('run-evidence');
  const evidenceToggle = byId('run-evidence-toggle');
  const groups = [...document.querySelectorAll('.run-sidebar-section[data-group]')];
  const statusLabels = {
    open: 'Running', answered: 'Finished', abandoned: 'Abandoned',
    budget_exceeded: 'Budget exceeded', cancelled: 'Stopped',
    interrupted: 'Interrupted', error: 'Failed',
  };
  let cursor = 0;
  let selected = null;
  let busy = false;
  let online = false;
  let refreshing;
  let listSignature;
  let findingsSignature;

  function element(tag, text) {
    const node = document.createElement(tag);
    node.textContent = text;
    return node;
  }

  function setText(id, text) {
    const node = byId(id);
    if (node.textContent !== text) node.textContent = text;
  }

  function title(run) {
    return run.needs_approval ? 'Needs approval' : statusLabels[run.status] || run.status;
  }

  function when(iso) {
    return new Date(iso).toLocaleString(undefined, { dateStyle: 'short', timeStyle: 'short' });
  }

  function runLink(id) {
    return `/agent-runs?run_id=${encodeURIComponent(id)}`;
  }

  async function request(url, options = {}) {
    const response = await fetch(url, { signal: AbortSignal.timeout(30000), ...options });
    if (!response.ok) {
      const payload = await response.json().catch(() => null);
      throw new Error(typeof payload?.detail === 'string' ? payload.detail : `Request failed (${response.status})`);
    }
    return response.json();
  }

  function renderList(runs) {
    const signature = JSON.stringify(runs);
    if (signature === listSignature) return;
    listSignature = signature;
    const focusedId = document.activeElement?.dataset.runLink;
    let focusedLink;
    const lists = { approval: [], active: [], history: [] };
    for (const run of runs) {
      const group = run.needs_approval ? 'approval' : run.status === 'open' ? 'active' : 'history';
      const li = element('li', '');
      const link = element('a', '');
      link.href = runLink(run.run_id);
      link.dataset.runLink = run.run_id;
      if (run.run_id === runId) link.setAttribute('aria-current', 'page');
      if (run.run_id === focusedId) focusedLink = link;
      link.append(
        element('strong', run.study_label),
        element('small', `${title(run)} · ${run.agent_label} · ${when(run.started_at)}`),
        element('small', `Study …${run.study_uid.slice(-8)} · Run …${run.run_id.slice(-6)}`),
      );
      li.append(link);
      lists[group].push(li);
    }
    for (const group of groups) {
      const items = lists[group.dataset.group];
      group.querySelector('ul').replaceChildren(...items);
      group.hidden = items.length === 0;
    }
    focusedLink?.focus({ preventScroll: true });
    setText('run-list-empty', 'No runs yet.');
    byId('run-list-empty').hidden = runs.length !== 0;
  }

  function renderControls() {
    if (!selected) return;
    const approval = selected.approval;
    const actionable = online && !busy;
    const cancel = byId('run-cancel');
    cancel.hidden = selected.status !== 'open' && !approval?.interrupted;
    cancel.disabled = !actionable || selected.cancelling;
    byId('run-approval').hidden = !approval;
    byId('run-approve').disabled = !actionable || !approval?.checkpoint_id;
    byId('run-deny').disabled = byId('run-approve').disabled;
    if (approval) {
      setText('run-approval-summary', approval.summary || approval.tool);
      setText('run-approval-scope', approval.interrupted
        ? `This run was interrupted. Your decision applies to the saved ${approval.toolset} checkpoint.`
        : `Approval allows the ${approval.toolset} toolset for this run.`);
    }
  }

  function showImage(url, label) {
    byId('run-image-link').href = url;
    byId('run-image-preview').src = url;
    byId('run-image-preview').alt = label;
    setText('run-image-caption', label);
    byId('run-image').hidden = false;
    byId('run-no-image').hidden = true;
  }

  function showEvidence(visible) {
    evidence.hidden = !visible;
    evidenceToggle.setAttribute('aria-expanded', String(visible));
  }

  function renderRun(run) {
    selected = run;
    detail.hidden = false;
    setText('run-study', run.study_label);
    setText('run-study-uid', `Study ${run.study_uid} · Run ${run.run_id}`);
    setText('run-state', `${run.cancelling ? 'Stopping' : title(run)} · ${run.agent_label} · ${when(run.started_at)}`);
    setText('run-request-summary', [run.request, run.protocol && `Protocol: ${run.protocol}`].filter(Boolean).join(' · '));
    const note = [run.note, run.fallback && `Fallback: ${run.fallback}`].filter(Boolean).join(' · ');
    setText('run-note', note);
    byId('run-note').hidden = !note;
    byId('run-reading-room').href = `/studies/${encodeURIComponent(run.study_uid)}`;
    byId('run-replay').href = `/runs/${encodeURIComponent(runId)}/replay`;
    renderControls();

    for (const call of run.calls) {
      const li = element('li', '');
      const step = `Step ${call.seq} · ${call.tool.replaceAll('_', ' ')}`;
      const time = element('time', when(call.at));
      time.dateTime = call.at;
      time.className = 'note';
      li.append(element('strong', step), time);
      if (call.error_code) {
        const message = call.error_code === 'permission_pending' ? 'Approval requested' : call.error_code.replaceAll('_', ' ');
        li.append(element('span', message));
      }
      const view = call.result?.view_url;
      if (typeof view === 'string' && view.startsWith('/agent/views/')) {
        const button = element('button', 'Show image');
        button.type = 'button';
        button.className = 'btn btn--sm btn--quiet';
        button.addEventListener('click', () => {
          showImage(view, step);
          showEvidence(true);
          if (matchMedia('(max-width: 1000px)').matches) evidence.scrollIntoView({ block: 'start' });
        });
        li.append(button);
        if (byId('run-image').hidden) showImage(view, step);
      }
      byId('run-activity').append(li);
      cursor = call.seq;
    }
    byId('run-no-activity').hidden = cursor !== 0;

    const signature = JSON.stringify(run.findings);
    if (signature !== findingsSignature) {
      findingsSignature = signature;
      byId('run-findings').replaceChildren(...run.findings.map(finding =>
        element('li', finding.text || finding.concept?.display || 'See finding in the run trace')));
      byId('run-no-findings').hidden = run.findings.length !== 0;
    }
  }

  function refresh() {
    if (refreshing) return refreshing;
    const params = new URLSearchParams();
    if (runId) {
      params.set('run_id', runId);
      params.set('cursor', cursor);
    }
    refreshing = request(`/ui/agent-runs?${params}`).then(data => {
      online = true;
      workspaceStatus.textContent = '';
      renderList(data.runs);
      if (data.selected) renderRun(data.selected);
    }).catch(error => {
      online = false;
      workspaceStatus.textContent = `Could not update runs: ${error.message}`;
      if (listSignature === undefined) setText('run-list-empty', 'Run list unavailable.');
      renderControls();
    }).finally(() => { refreshing = undefined; });
    return refreshing;
  }

  if (form) {
    const agent = form.elements.agent;
    const protocol = form.elements.protocol;
    const updateProtocol = () => {
      protocol.disabled = agent.value !== 'runner';
      byId('run-protocol-field').hidden = protocol.disabled || protocol.options.length === 1;
    };
    agent.addEventListener('change', updateProtocol);
    updateProtocol();
    form.elements.request.addEventListener('keydown', event => {
      if (event.key !== 'Enter' || !(event.ctrlKey || event.metaKey) || event.isComposing) return;
      event.preventDefault();
      form.requestSubmit();
    });
  }

  if (form) form.addEventListener('submit', async event => {
    event.preventDefault();
    const submit = form.querySelector('button[type="submit"]');
    if (submit.disabled) return;
    const study = encodeURIComponent(form.dataset.study || form.elements.study_uid.value);
    const option = form.elements.agent.selectedOptions[0];
    const instructions = form.elements.request.value.trim();
    if (!instructions) {
      setText('start-error', 'Enter read instructions.');
      form.elements.request.focus();
      return;
    }
    setText('start-error', '');
    submit.disabled = true;
    try {
      // Starting creates a durable run. Do not time out and invite a duplicate submit.
      const run = await request(`/ui/studies/${study}/runs`, {
        method: 'POST', signal: undefined, headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          agent: option.value, request: instructions, ...option.dataset,
          protocol: form.elements.protocol.disabled ? undefined : form.elements.protocol.value,
        }),
      });
      location.assign(runLink(run.run_id));
    } catch (error) {
      setText('start-error', `Could not confirm the run started: ${error.message}. Check the run list before trying again.`);
      submit.disabled = false;
      void refresh();
    }
  });

  async function act(url, options) {
    if (busy || !online) return;
    busy = true;
    renderControls();
    setText('run-action-error', '');
    try {
      await request(url, { method: 'POST', ...options });
    } catch (error) {
      setText('run-action-error', error.message);
    } finally {
      await refreshing;
      await refresh();
      busy = false;
      renderControls();
    }
  }

  function decide(approve) {
    const checkpoint = selected?.approval?.checkpoint_id;
    if (!checkpoint) return;
    const study = encodeURIComponent(selected.study_uid);
    void act(`/ui/studies/${study}/permissions/decision`, {
      headers: { 'Content-Type': 'application/json', 'X-Radion-Reviewer': window.radionReviewer() },
      body: JSON.stringify({ run_id: runId, checkpoint_id: checkpoint, approve }),
    });
  }

  if (detail) {
    evidenceToggle.addEventListener('click', () => showEvidence(evidence.hidden));
    byId('run-approve').addEventListener('click', () => decide(true));
    byId('run-deny').addEventListener('click', () => decide(false));
    byId('run-cancel').addEventListener('click', () => act(`/ui/sessions/${encodeURIComponent(runId)}/cancel`));
  }
  document.addEventListener('visibilitychange', () => { if (!document.hidden) void refresh(); });
  window.addEventListener('pageshow', event => { if (event.persisted) void refresh(); });
  window.setInterval(() => { if (!document.hidden) void refresh(); }, 3000);
  void refresh();
})();
