import { For, Show, createEffect, createSignal, onSettled } from "solid-js";
import { render } from "@solidjs/web";
import "./style.css";
type Study = { study_uid: string; description?: string; modality?: string; last_analyzed_at?: string };
type Run = { run_id: string; study_uid?: string; agent_label: string; status: string; started_at: string; cost: Record<string, number>; note?: string };
type Session = { session_id: string; run: Run; cursor: number; checklist: { checked: Record<string, boolean>; not_checked: string[] } };
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/ui${path}`, { headers: { "Content-Type": "application/json" }, ...init });
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}
// Explicit fetch with an imperative reload, replacing Solid 1's createResource.
// Solid 2 reads async values through a computation plus <Loading>, which cannot
// serve the run card: its event stream needs the session cursor inside an effect.
// The version counter keeps the latest request winning, so a superseded response
// cannot overwrite a newer one.
function createFetcher<T>(load: () => Promise<T>, onError?: (caught: unknown) => void) {
  const [data, setData] = createSignal<T | undefined>(undefined);
  let version = 0;
  async function reload() {
    const current = ++version;
    try {
      const result = await load();
      if (current === version) setData(() => result);
    } catch (caught) {
      if (current === version) { setData(() => undefined); onError?.(caught); }
    }
  }
  return { data, reload };
}
function App() {
  const [selectedStudy, setSelectedStudy] = createSignal<Study>();
  const [selectedRuns, setSelectedRuns] = createSignal<Run[]>([]);
  const [error, setError] = createSignal("");
  const studies = createFetcher(() => request<{ studies: Study[] }>("/studies"), caught => setError(String(caught)));
  onSettled(() => { void studies.reload(); });
  async function selectStudy(study: Study) {
    setSelectedStudy(() => study);
    setError("");
    try {
      const result = await request<{ runs: Run[] }>(`/studies/${encodeURIComponent(study.study_uid)}/runs`);
      setSelectedRuns(() => result.runs);
    } catch (caught) { setError(String(caught)); }
  }
  async function startRun() {
    const study = selectedStudy();
    if (!study) return;
    await request(`/studies/${encodeURIComponent(study.study_uid)}/runs`, {
      method: "POST", body: JSON.stringify({ agent: "scripted", request: "Full systematic read" }),
    });
    await selectStudy(study);
  }
  return <main>
    <aside>
      <div class="brand">radion</div>
      <button onClick={() => studies.reload()}>Refresh studies</button>
      <div class="study-list"><For each={studies.data()?.studies ?? []}>{study =>
        <button class={{ selected: selectedStudy()?.study_uid === study.study_uid }} onClick={() => selectStudy(study)}>
          <strong>{study.description || study.study_uid}</strong><small>{study.modality} · {study.study_uid}</small>
        </button>
      }</For></div>
    </aside>
    <section class="workspace">
      <header><div><span class="muted">Reading room</span><h1>{selectedStudy()?.description || "Select a study"}</h1></div><button disabled={!selectedStudy()} onClick={startRun}>Run agent</button></header>
      <Show when={error()}><p class="error">{error()}</p></Show>
      <Show when={selectedStudy()} fallback={<div class="empty">Choose a study to inspect its durable sessions.</div>}>
        <div class="grid"><section class="panel"><h2>Sessions</h2><div class="run-list"><For each={selectedRuns()}>{run => <RunCard run={run} onRefresh={() => selectStudy(selectedStudy()!)} />}</For></div></section>
          <Comparison runs={selectedRuns()} /></div>
      </Show>
    </section>
  </main>;
}
function RunCard(props: { run: Run; onRefresh: () => void }) {
  const [events, setEvents] = createSignal<string[]>([]);
  const session = createFetcher(() => request<Session>(`/sessions/${props.run.run_id}`));
  // Refetch when this card is reused for a different run, as the Solid 1
  // resource source did.
  createEffect(() => props.run.run_id, () => { void session.reload(); });
  createEffect(() => session.data()?.cursor ?? 0, (cursor) => {
    const source = new EventSource(`/ui/runs/${props.run.run_id}/events?cursor=${cursor}`);
    source.addEventListener("step", event => setEvents(items => [...items, (event as MessageEvent).data]));
    source.addEventListener("done", () => { source.close(); props.onRefresh(); });
    return () => source.close();
  });
  async function cancel() { await request(`/sessions/${props.run.run_id}/cancel`, { method: "POST" }); props.onRefresh(); }
  return <article class="run-card"><div class="run-heading"><strong>{props.run.agent_label}</strong><span class={`status ${props.run.status}`}>{props.run.status}</span></div>
    <small>{new Date(props.run.started_at).toLocaleString()}</small><Show when={session.data()}>
      <div class="checklist"><For each={Object.entries(session.data()!.checklist.checked)}>{([label, checked]) => <span class={{ done: checked }}>{checked ? "✓" : "○"} {label.replaceAll("_", " ")}</span>}</For></div>
      <Show when={props.run.status === "open"}><button class="quiet" onClick={cancel}>Cancel session</button></Show>
      <small>{events().length} new events · {session.data()!.checklist.not_checked.length} unchecked</small>
    </Show></article>;
}
function Comparison(props: { runs: Run[] }) {
  const comparable = () => props.runs.slice(0, 2);
  return <section class="panel"><h2>Compare</h2><Show when={comparable().length > 0} fallback={<div class="empty">Run the first session to compare traces.</div>}>
    <div class="comparison"><For each={comparable()}>{run => <div><strong>{run.agent_label}</strong><span>{run.status}</span><small>{run.cost?.calls ?? 0} calls · {Math.round(run.cost?.seconds ?? 0)}s</small></div>}</For></div>
    </Show></section>;
}
render(() => <App />, document.getElementById("root")!);
