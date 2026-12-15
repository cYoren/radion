(() => {
  const dialog = document.getElementById('run-search');
  const trigger = document.getElementById('run-search-trigger');
  const input = document.getElementById('run-search-query');
  const results = document.getElementById('run-search-results');
  const status = document.getElementById('run-search-status');
  const selectedStatus = document.getElementById('run-search-highlight');
  const newRun = document.getElementById('new-agent-run');
  const mac = /Mac/i.test(navigator.userAgentData?.platform || navigator.platform);
  document.getElementById('run-search-shortcut').textContent = mac ? '⌘ K' : 'Ctrl K';
  trigger.setAttribute('aria-keyshortcuts', mac ? 'Meta+K' : 'Control+K');
  newRun.setAttribute('aria-keyshortcuts', mac ? 'Meta+Shift+O' : 'Control+Shift+O');
  const commands = [
    { label: 'New run', href: newRun.href, detail: mac ? '⌘ ⇧ O' : 'Ctrl Shift O' },
    { label: 'Open Worklist', href: '/worklist', detail: 'Choose or import a study' },
    { label: 'Open Reading Room', href: '/', detail: 'Review studies' },
  ];
  let timer;
  let currentSearch;
  let activeIndex = -1;
  let returnFocus;

  function highlight(index, scroll = true) {
    const choices = [...results.querySelectorAll('a')];
    if (!choices.length) return;
    activeIndex = (index + choices.length) % choices.length;
    choices.forEach((choice, i) => choice.toggleAttribute('data-highlighted', i === activeIndex));
    if (scroll) {
      const choice = choices[activeIndex];
      selectedStatus.textContent = `${choice.innerText}, result ${activeIndex + 1} of ${choices.length}`;
      choice.scrollIntoView({ block: 'nearest' });
    }
  }

  function render(items) {
    const focusedHref = results.contains(document.activeElement) ? document.activeElement.href : null;
    const rows = items.map(item => {
      const row = document.createElement('li');
      const link = document.createElement('a');
      const description = document.createElement('small');
      link.href = item.href;
      link.textContent = item.label;
      description.textContent = item.detail;
      link.append(description);
      row.append(link);
      return row;
    });
    results.replaceChildren(...rows);
    activeIndex = -1;
    highlight(0, false);
    if (focusedHref) (rows.find(row => row.firstChild.href === focusedHref)?.firstChild || input).focus();
  }

  function search() {
    clearTimeout(timer);
    currentSearch?.abort();
    const query = input.value.trim();
    selectedStatus.textContent = '';
    const matchingCommands = commands.filter(item => item.label.toLowerCase().includes(query.toLowerCase()));
    render(matchingCommands);
    status.textContent = query ? 'Searching run history…' : '';
    if (!query) return;
    const pending = new AbortController();
    currentSearch = pending;
    timer = setTimeout(async () => {
      try {
        const response = await fetch('/ui/agent-runs/search', {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ q: query }),
          signal: AbortSignal.any([pending.signal, AbortSignal.timeout(10000)]),
        });
        if (!response.ok) throw new Error(`Search failed (${response.status})`);
        const { runs } = await response.json();
        if (pending.signal.aborted) return;
        render([...matchingCommands, ...runs.map(run => ({
          label: run.study_label,
          href: `/agent-runs?run_id=${encodeURIComponent(run.run_id)}`,
          detail: [run.request, run.agent_label, `Run …${run.run_id.slice(-6)}`].filter(Boolean).join(' · '),
        }))]);
        status.textContent = runs.length ? `${runs.length} run${runs.length === 1 ? '' : 's'} found` : 'No matching runs.';
      } catch {
        if (!pending.signal.aborted) status.textContent = 'Run search failed. Change the query to retry.';
      }
    }, 160);
  }

  function toggleSearch() {
    if (dialog.open) {
      dialog.close();
    } else {
      returnFocus = document.activeElement;
      input.value = '';
      search();
      dialog.showModal();
    }
  }

  trigger.addEventListener('click', toggleSearch);
  document.getElementById('run-search-close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('close', () => {
    clearTimeout(timer);
    currentSearch?.abort();
    (returnFocus?.isConnected ? returnFocus : trigger).focus({ preventScroll: true });
  });
  input.addEventListener('input', search);
  input.addEventListener('keydown', event => {
    if (event.isComposing) return;
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      highlight(activeIndex + (event.key === 'ArrowDown' ? 1 : -1));
    } else if (event.key === 'Enter') {
      event.preventDefault();
      results.querySelector('a[data-highlighted]')?.click();
    }
  });
  document.addEventListener('keydown', event => {
    const mod = mac ? event.metaKey && !event.ctrlKey : event.ctrlKey && !event.metaKey;
    if (!mod || event.altKey || event.defaultPrevented || event.isComposing || event.repeat) return;
    const key = event.key.toLowerCase();
    if (key === 'k' && !event.shiftKey) {
      event.preventDefault();
      toggleSearch();
    } else if (key === 'o' && event.shiftKey && !dialog.open && !document.getElementById('start-run')) {
      event.preventDefault();
      newRun.click();
    }
  });
})();
