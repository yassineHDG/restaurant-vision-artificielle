"use strict";

(function () {
  const demo = document.body.dataset.demo === "true";
  const RECONNECT_MS = 3000;
  const STATUS_MS = 1000;
  const HISTORY_MS = 10000;
  const byId = id => document.getElementById(id);
  const stream = byId("stream");
  const liveStage = byId("live-stage");
  const fullscreenButton = byId("video-fullscreen");
  const entranceStream = byId("entrance-stream");
  const entrancePlaceholder = byId("entrance-placeholder");
  const overlay = byId("video-overlay");
  const overlayText = byId("video-overlay-text");
  const processingBadge = byId("processing-badge");
  const tableList = byId("table-list");
  const settingsDialog = byId("settings-dialog");
  const settingsForm = byId("settings-form");
  let reconnectTimer = null;
  let entranceReconnectTimer = null;
  let processingState = "starting";
  let entranceActive = false;
  let entranceConnected = false;
  let lastStatus = {tables: [], cameras: {}};
  let operationsSnapshot = {tables: {}, alerts: [], cameras: {}};
  let statusPending = false;
  let tableRenderKey = "";
  let detailRenderKey = "";
  let alertsRenderKey = "";
  let recentRenderKey = "";
  let settingsRequest = 0;
  let tablePolygons = {};
  let cameraRatio = null;     // width / height of the camera alone, without the panel drawn beside it
  let selectedTable = null;

  // ---------- Helpers ----------
  function setText(id, value) {
    const node = byId(id);
    if (node) node.textContent = value;
  }

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  const plural = (count, word) => `${count} ${word}${count > 1 ? "s" : ""}`;

  function formatDuration(seconds) {
    if (seconds === null || seconds === undefined) return "—";
    const total = Math.max(0, Math.floor(seconds));
    const hours = Math.floor(total / 3600);
    const pad = value => String(value).padStart(2, "0");
    const rest = `${pad(Math.floor((total % 3600) / 60))}:${pad(total % 60)}`;
    return hours > 0 ? `${pad(hours)}:${rest}` : rest;
  }

  function formatWait(seconds) {
    if (seconds === null || seconds === undefined) return "—";
    if (seconds < 60) return `${Math.round(seconds)} s`;
    return `${Math.round(seconds / 60)} min`;
  }

  const formatRelease = seconds => seconds === null || seconds === undefined ? "—" : (seconds < 1 ? "d’un moment à l’autre" : `dans ${formatWait(seconds)}`);

  function formatTime(iso) {
    const date = new Date(iso);
    return Number.isNaN(date.getTime()) ? "" : date.toLocaleTimeString("fr-FR", {hour: "2-digit", minute: "2-digit"});
  }

  function setConnection(state, label) {
    byId("connection-dot").className = `status-dot${state ? ` is-${state}` : ""}`;
    setText("connection-label", label);
  }

  function setCount(id, count) {
    const badge = byId(id);
    badge.hidden = !count;
    badge.textContent = count;
  }

  // ---------- Pages ----------
  const views = ["direct", "file", "historique", "modeles"];
  function showView() {
    const asked = location.hash.slice(1);
    const view = views.includes(asked) ? asked : "direct";
    for (const name of views) byId(`view-${name}`).hidden = name !== view;
    for (const link of document.querySelectorAll(".rail-link[data-view]")) {
      if (link.dataset.view === view) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    document.title = `${byId(`title-${view}`).textContent} | Restaurant Vision`;
    window.scrollTo(0, 0);
    window.dispatchEvent(new Event("resize"));   // charts and zoom measure themselves when visible
  }
  window.addEventListener("hashchange", showView);

  // ---------- Full screen: video, alerts, figures and floor plan together ----------
  function setFullscreenState(active) {
    liveStage.classList.toggle("is-fullscreen", active);
    fullscreenButton.setAttribute("aria-pressed", String(active));
    fullscreenButton.lastElementChild.textContent = active ? "Quitter le plein écran" : "Plein écran";
  }

  function setFullscreenFallback(active) {
    liveStage.classList.toggle("is-fullscreen-fallback", active);
    document.body.classList.toggle("has-fullscreen", active);
    setFullscreenState(active);
    fullscreenButton.focus();
  }

  async function toggleFullscreen() {
    if (liveStage.classList.contains("is-fullscreen-fallback")) return setFullscreenFallback(false);
    if (document.fullscreenElement === liveStage) return document.exitFullscreen();
    if (!liveStage.requestFullscreen) return setFullscreenFallback(true);
    try { await liveStage.requestFullscreen(); } catch (_error) { setFullscreenFallback(true); }
  }

  fullscreenButton.addEventListener("click", toggleFullscreen);
  stream.addEventListener("dblclick", toggleFullscreen);
  document.addEventListener("fullscreenchange", () => setFullscreenState(document.fullscreenElement === liveStage));
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && liveStage.classList.contains("is-fullscreen-fallback")) setFullscreenFallback(false);
  });

  // ---------- Tables ----------
  const stateLabels = FloorPlan.STATE_LABELS;
  const floorPlan = FloorPlan.create(byId("floor-plan"), id => selectTable(id === selectedTable ? null : id));

  const operational = id => (operationsSnapshot.tables || {})[id] || {};
  const tableState = table => operational(table.id).state || table.state || table.status || "free";

  function selectTable(id) {
    selectedTable = id;
    renderTables(lastStatus.tables || []);
  }

  async function runTableAction(tableId, action, button) {
    button.disabled = true;
    setText("table-message", "");
    try {
      const response = await fetch(`/api/tables/${encodeURIComponent(tableId)}/actions/${action}`, {method: "POST"});
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "Action refusée");
      await pollOperations();
    } catch (error) {
      button.disabled = false;
      setText("table-message", error.message);
    }
  }

  function tableAction(table) {
    const state = tableState(table);
    const served = operational(table.id).served;
    if (state === "occupied" && served) return element("span", "served", "Servie");
    const [action, label] = {occupied: ["served", "Marquer servie"], needs_cleaning: ["ready", "Marquer prête"]}[state] || [];
    if (!action) return null;
    const button = element("button", "button is-small", label);
    button.type = "button";
    button.addEventListener("click", event => { event.stopPropagation(); runTableAction(table.id, action, button); });
    return button;
  }

  function renderDetail(tables) {
    const table = tables.find(item => item.id === selectedTable);
    const info = table ? operational(table.id) : null;
    const next = tables.map(item => operational(item.id).predicted_release_seconds).filter(value => value !== null && value !== undefined);
    const key = JSON.stringify([tables.length, table, info, table ? 0 : next.length && formatRelease(Math.min(...next))]);
    if (key === detailRenderKey) return;
    detailRenderKey = key;
    const box = byId("table-detail");
    if (!table) {
      box.replaceChildren(element("p", "table-hint", tables.length
        ? `${next.length ? `Prochaine table libérée ${formatRelease(Math.min(...next))}. ` : ""}Choisissez une table pour voir son détail.`
        : "Aucune table configurée. Dessinez-les dans Calibration."));
      return;
    }
    const state = tableState(table);
    const title = element("p", "detail-title");
    title.append(element("strong", "", table.id), element("span", `state state-${state}`, stateLabels[state] || state));
    const action = tableAction(table);
    if (action) title.append(action);
    const facts = element("dl", "detail-facts");
    for (const [name, value] of [
      ["Clients", `${table.guests} sur ${table.capacity}`],
      ["Installés depuis", formatDuration(table.occupancy_seconds)],
      ["Se libère", formatRelease(info.predicted_release_seconds)],
    ].slice(0, state === "occupied" ? 3 : 1)) {
      const pair = element("div");
      pair.append(element("dt", "", name), element("dd", "", value));
      facts.append(pair);
    }
    box.replaceChildren(title, facts);
  }

  // Outline the chosen table on the video, at the calibrated place.
  function renderHighlight() {
    const svg = byId("video-highlight");
    svg.replaceChildren();
    const points = tablePolygons[selectedTable];
    const height = stream.naturalHeight;
    if (!points || points.length < 3 || !height || !cameraRatio || demo) return;
    const width = Math.min(stream.naturalWidth, height * cameraRatio);
    const left = stream.naturalWidth - width;      // panel of SHOW_DASHBOARD, on the left of the picture
    svg.setAttribute("viewBox", `0 0 ${stream.naturalWidth} ${height}`);
    const polygon = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
    polygon.setAttribute("points", points.map(([x, y]) => `${left + x * width},${y * height}`).join(" "));
    svg.appendChild(polygon);
  }

  function renderTables(tables) {
    if (selectedTable && !tables.some(table => table.id === selectedTable)) selectedTable = null;
    renderDetail(tables);
    const key = JSON.stringify([selectedTable, Boolean(Object.keys(tablePolygons).length), operationsSnapshot.alerts, tables.map(table => [table, operational(table.id)])]);
    if (key === tableRenderKey) return;
    tableRenderKey = key;
    renderHighlight();
    const states = Object.fromEntries(tables.map(table => [table.id, tableState(table)]));
    const alertTables = new Set((operationsSnapshot.alerts || []).filter(alert => !alert.acknowledged && alert.table_id).map(alert => alert.table_id));
    floorPlan.update({tables, polygons: tablePolygons, states, alertTables, selected: selectedTable});

    byId("floor-legend").replaceChildren(...["occupied", "needs_cleaning", "ready", "free"].map(state => {
      const item = element("li", `is-${state}`);
      item.append(element("i"), stateLabels[state], element("b", "", Object.values(states).filter(value => value === state).length));
      return item;
    }));

    if (!tables.length) {
      tableList.replaceChildren(element("p", "empty-state", "Aucune table configurée."));
      return;
    }
    tableList.replaceChildren(...tables.map(table => {
      const row = element("div", `table-row${table.id === selectedTable ? " is-selected" : ""}`);
      const name = element("button", "table-name", table.id);
      name.type = "button";
      name.addEventListener("click", () => selectTable(table.id === selectedTable ? null : table.id));
      const guests = element("span", "", `${table.guests} / ${table.capacity}`);
      guests.title = "Clients sur places";
      const duration = element("span", "", formatDuration(table.occupancy_seconds));
      duration.title = "Installés depuis";
      const action = element("span", "table-action-cell");
      const content = tableAction(table);
      if (content) action.append(content);
      row.append(name, element("span", `state state-${states[table.id]}`, stateLabels[states[table.id]] || states[table.id]), guests, duration, action);
      return row;
    }));
  }

  byId("floor-mode").addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button) return;
    for (const item of byId("floor-mode").children) item.setAttribute("aria-checked", String(item === button));
    byId("floor-plan-body").hidden = button.dataset.mode !== "plan";
    tableList.hidden = button.dataset.mode !== "liste";
  });

  async function loadPolygons() {
    try {
      const response = await fetch("/api/calibration", {cache: "no-store"});
      if (!response.ok) return;
      const dining = ((await response.json()).cameras || []).find(camera => camera.role === "dining");
      tablePolygons = Object.fromEntries((dining?.regions?.tables || []).map(table => [table.id, table.display_polygon || []]));
      renderTables(lastStatus.tables || []);
      const frame = new Image();
      frame.addEventListener("load", () => { cameraRatio = frame.naturalWidth / frame.naturalHeight; renderHighlight(); });
      frame.src = "/api/calibration/frame/dining";
    } catch (_error) { /* le plan s’affiche alors en rangées */ }
  }

  // ---------- Live status ----------
  function renderStatus(data) {
    lastStatus = data;
    processingState = data.state;
    setText("metric-guests", data.seated_guests);
    setText("metric-capacity", `sur ${data.total_capacity} places`);
    setText("source-label", demo ? "Simulation : rejouez les observations étape par étape." : (data.cameras?.dining?.label || data.source || ""));
    setText("table-count-badge", plural(data.total_tables, "table"));

    const gpu = data.gpu || {};
    setText("gpu-label", gpu.name ? gpu.name.replace("NVIDIA GeForce ", "") : "GPU non détecté");
    entranceActive = Boolean(data.cameras?.entrance?.active);
    if (demo) {
      entrancePlaceholder.textContent = data.cameras.entrance.state === "stale"
        ? "Caméra d’entrée interrompue (simulation)" : "Pas d’image en simulation : les personnes sont simulées.";
    } else if (entranceActive && !entranceConnected) {
      entranceConnected = true;
      entrancePlaceholder.hidden = true;
      connectEntranceStream();
    } else if (!entranceActive) {
      entrancePlaceholder.hidden = false;
      setText("queue-badge", "Non configurée");
    }
    const labels = {starting: "Démarrage", warming_up: "Préparation du modèle", running: "En direct", completed: "Vidéo terminée", stopped: "Arrêtée", reconnecting: "Reconnexion", stale: "Flux interrompu", error: "Erreur du modèle", idle: "En attente"};
    processingBadge.textContent = demo ? "Simulation" : (labels[data.state] || data.state);
    processingBadge.dataset.state = demo ? "demo" : data.state;
    if (["completed", "stopped"].includes(data.state)) {
      overlay.hidden = true;
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
    if (data.state === "error") {
      setConnection("error", "Erreur de traitement");
      overlay.hidden = false;
      overlayText.textContent = data.error || "Le traitement vidéo a échoué.";
    }
  }

  function renderCameraHealth(cameras) {
    const labels = {running: "en ligne", stale: "interrompue", reconnecting: "reconnexion", error: "erreur", stopped: "arrêtée", completed: "terminée", starting: "démarrage", warming_up: "préparation"};
    byId("camera-health-list").replaceChildren(...Object.entries(cameras || {}).map(([role, camera]) => {
      const item = element("li");
      const state = camera.active ? camera.state : "off";
      item.append(element("span", `status-dot${state === "running" ? " is-live" : ["stale", "error", "reconnecting"].includes(state) ? " is-error" : ""}`),
        `${{dining: "Salle", entrance: "Entrée"}[camera.role || role] || camera.label || role} ${camera.active ? (labels[camera.state] || camera.state) : "non configurée"}`);
      if (camera.reconnects) item.title = plural(camera.reconnects, "reconnexion");
      return item;
    }));
  }

  // ---------- Queue ----------
  function renderQueue(data) {
    const confirmed = data.confirmed_queue_count || 0;
    const uncertain = data.uncertain_queue_count || 0;
    const groups = data.confirmed_group_count || 0;
    setText("metric-queue", confirmed);
    setText("metric-queue-detail", `${plural(groups, "groupe")}${uncertain ? `, ${uncertain} à confirmer` : ""}`);
    setText("queue-confirmed", confirmed);
    setText("queue-uncertain", uncertain);
    setText("queue-staff", data.staff_visible || 0);
    setCount("nav-queue", confirmed);
    const badge = byId("queue-badge");
    if (demo || entranceActive || data.calibration_required) {
      badge.textContent = data.calibration_required ? "À calibrer" : (data.state === "stale" ? "Flux interrompu" : (demo ? "Simulation" : (data.state === "running" ? "En direct" : "En attente")));
      badge.dataset.state = data.calibration_required ? "stale" : (demo && data.state !== "stale" ? "demo" : data.state);
    }
    setText("queue-summary", data.calibration_required
      ? "Dessinez la zone de file dans Calibration avant de compter les attentes."
      : (confirmed ? `${plural(confirmed, "personne")} dans ${plural(groups, "groupe")}. Attente moyenne : ${formatWait(data.average_wait_seconds || 0)}.` : "Personne n’attend."));

    const stateText = {confirmed: "en attente", uncertain: "à confirmer", excluded_staff: "staff"};
    const tracks = (data.tracks || []).filter(item => item.in_queue !== false && stateText[item.queue_state]).slice(0, 10);
    byId("queue-tracks").replaceChildren(...(tracks.length ? tracks.map(track => {
      const row = element("div", `queue-track is-${track.queue_state}`);
      row.append(element("strong", "", `Personne ${track.track_id}`),
        element("span", "", `${stateText[track.queue_state]}${track.group_id ? `, groupe ${track.group_id}` : ""}`),
        element("b", "", formatDuration(track.dwell_seconds)));
      return row;
    }) : [element("p", "empty-state", "Personne dans la zone d’attente.")]));
  }

  function renderQueueLimit(limit) {
    if (!limit) return;
    const people = limit.queue_people || 0;
    const max = limit.limit_people || 0;
    setText("queue-limit-value", people);
    setText("queue-limit-max", `sur ${plural(max, "personne")} au maximum`);
    setText("queue-limit-message", limit.message || "");
    byId("queue-limit-fill").style.width = `${max ? Math.min(100, people / max * 100) : (people ? 100 : 0)}%`;
    byId("queue-limit").classList.toggle("is-over", (limit.over_limit_people || 0) > 0);
    const placed = new Map((limit.placements || []).map(item => [item.table_id, item]));
    const tables = limit.tables_soon || [];
    byId("soon-list").replaceChildren(...(tables.length ? tables.map(table => {
      const row = element("div", "soon-row");
      const group = placed.get(table.id);
      row.append(element("strong", "", table.id), element("span", "", `${table.capacity} places`),
        element("span", "", table.available_in_seconds < 1 ? "maintenant" : `dans ${formatWait(table.available_in_seconds)}`),
        element("b", group ? "is-placed" : "", group ? `Groupe ${group.group_id ?? ""} (${group.party_size} pers.)` : "Personne prévu"));
      return row;
    }) : [element("p", "empty-state", `Aucune table ne se libère dans les ${limit.horizon_minutes || "prochaines"} min.`)]));
  }

  // ---------- Alerts ----------
  const soundButton = byId("sound-button");
  let soundOn = false;
  let audio = null;
  let heardAlerts = null;      // ids already announced; null until the first answer
  try { soundOn = localStorage.getItem("rv-sound") === "on"; } catch (_error) { /* son coupé */ }

  function renderSound() {
    soundButton.setAttribute("aria-pressed", String(soundOn));
    soundButton.querySelector("use").setAttribute("href", soundOn ? "#i-sound-on" : "#i-sound-off");
    soundButton.lastElementChild.textContent = soundOn ? "Son activé" : "Son coupé";
  }

  function beep(urgent) {
    try {
      audio = audio || new AudioContext();
      audio.resume();
      (urgent ? [880, 660, 880] : [660]).forEach((frequency, index) => {
        const start = audio.currentTime + index * 0.18;
        const tone = audio.createOscillator();
        const gain = audio.createGain();
        tone.frequency.value = frequency;
        gain.gain.setValueAtTime(0.0001, start);
        gain.gain.exponentialRampToValueAtTime(0.2, start + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.0001, start + 0.16);
        tone.connect(gain).connect(audio.destination);
        tone.start(start);
        tone.stop(start + 0.17);
      });
    } catch (_error) { /* pas de sortie audio */ }
  }

  soundButton.addEventListener("click", () => {
    soundOn = !soundOn;
    try { localStorage.setItem("rv-sound", soundOn ? "on" : "off"); } catch (_error) { /* gardé pour cette visite */ }
    renderSound();
    if (soundOn) beep(false);
  });

  function announce(alerts) {
    const fresh = heardAlerts === null ? [] : alerts.filter(alert => !alert.acknowledged && !heardAlerts.has(alert.id));
    heardAlerts = new Set(alerts.map(alert => alert.id));
    if (soundOn && fresh.length) beep(fresh.some(alert => alert.severity === "danger"));
  }

  async function acknowledge(alert, button) {
    button.disabled = true;
    setText("alert-message", "");
    try {
      const response = await fetch(`/api/alerts/${encodeURIComponent(alert.id)}/acknowledge`, {method: "POST"});
      if (!response.ok) throw new Error("L’alerte n’a pas pu être marquée comme vue. Réessayez.");
      await pollOperations();
    } catch (error) {
      button.disabled = false;
      setText("alert-message", error.message);
    }
  }

  function renderAlerts(alerts) {
    announce(alerts);
    const key = JSON.stringify(alerts);
    if (key === alertsRenderKey) return;
    alertsRenderKey = key;
    const waiting = alerts.filter(alert => !alert.acknowledged);
    setText("alert-count", alerts.length || "");
    setCount("nav-alerts", waiting.length);
    byId("alerts-panel").classList.toggle("is-calm", !alerts.length);
    if (!alerts.length) {
      byId("alerts-list").replaceChildren(element("p", "empty-state", "Aucune alerte active."));
      return;
    }
    const ordered = [...alerts].sort((a, b) => Number(Boolean(a.acknowledged)) - Number(Boolean(b.acknowledged)));
    byId("alerts-list").replaceChildren(...ordered.map(alert => {
      const item = element("article", `alert-item alert-${alert.severity}${alert.acknowledged ? " is-acknowledged" : ""}`);
      const content = element("div");
      const head = element("p", "alert-title");
      const title = element(alert.table_id ? "button" : "strong", "", alert.title);
      if (alert.table_id) {
        title.type = "button";
        title.title = `Montrer ${alert.table_id} sur le plan`;
        title.addEventListener("click", () => selectTable(alert.table_id));
      }
      head.append(title);
      const time = alert.opened_at && formatTime(alert.opened_at);
      if (time) head.append(element("small", "", `depuis ${time}`));
      content.append(head, element("p", "", alert.message));
      const button = element("button", "button is-small", alert.acknowledged ? "Vue" : "J’ai vu");
      button.type = "button";
      button.disabled = Boolean(alert.acknowledged);
      button.addEventListener("click", () => acknowledge(alert, button));
      item.append(content, button);
      return item;
    }));
  }

  function renderRecentAlerts(alerts) {
    const key = JSON.stringify(alerts);
    if (key === recentRenderKey) return;
    recentRenderKey = key;
    byId("recent-alerts").replaceChildren(...(alerts.length ? alerts.slice(0, 8).map(alert => {
      const row = element("div", "recent-row");
      row.append(element("strong", "", alert.title), element("span", "", `${formatTime(alert.opened_at)} à ${formatTime(alert.resolved_at)}`));
      return row;
    }) : [element("p", "empty-state", "Aucune depuis le démarrage du site.")]));
  }

  // ---------- Operations ----------
  function renderOperations(data) {
    operationsSnapshot = data;
    const tables = Object.values(data.tables || {});
    const occupied = tables.filter(table => table.state === "occupied").length;
    const ready = tables.filter(table => ["free", "ready"].includes(table.state)).length;
    setText("metric-occupancy-rate", `${Number(data.occupancy_rate || 0).toFixed(0)} %`);
    setText("metric-tables-detail", `${plural(occupied, "occupée")}, ${plural(ready, "disponible")}`);
    setText("metric-average-wait", formatWait(data.average_wait_seconds || 0));
    setText("metric-staff", data.staff_visible || 0);
    setText("metric-estimated-wait", formatWait(data.estimated_wait_seconds || 0));
    setText("queue-estimated-wait", formatWait(data.estimated_wait_seconds || 0));
    renderQueueLimit(data.queue_limit);
    renderAlerts(data.alerts || []);
    renderRecentAlerts(data.recent_alerts || []);
    renderCameraHealth(data.cameras || lastStatus.cameras);
    renderTables(lastStatus.tables || []);
  }

  async function pollStatus() {
    if (statusPending) return;
    statusPending = true;
    try {
      const response = await fetch("/api/status", {cache: "no-store"});
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      setConnection("live", "Connecté");
      renderStatus(await response.json());
      await Promise.all([pollQueue(), pollOperations()]);
    } catch (_error) { setConnection("error", "Serveur injoignable"); }
    finally { statusPending = false; }
  }

  async function pollQueue() {
    try { const response = await fetch("/api/queue", {cache: "no-store"}); if (response.ok) renderQueue(await response.json()); } catch (_error) { /* pollStatus signale la panne */ }
  }

  async function pollOperations() {
    if (demo) return loadDemo();
    try { const response = await fetch("/api/operations", {cache: "no-store"}); if (response.ok) renderOperations(await response.json()); } catch (_error) { /* pollStatus signale la panne */ }
  }

  // ---------- Simulation ----------
  const demoNext = byId("demo-next");
  const demoReset = byId("demo-reset");
  let demoHasNext = false;

  async function loadDemo(action) {
    demoNext.disabled = true;
    demoReset.disabled = true;
    try {
      const response = await fetch(action ? `/api/demo/${action}` : "/api/demo", {method: action ? "POST" : "GET", cache: "no-store"});
      if (!response.ok) throw new Error("Scénario indisponible.");
      const data = await response.json();
      renderStatus(data.status);
      renderOperations(data.operations);
      renderQueue(data.queue);
      setText("demo-step", `Étape ${data.step.number} sur ${data.step.total} : ${data.step.label}`);
      setConnection("live", "Simulation");
      demoHasNext = data.step.number < data.step.total;
      if (action) await pollHistory();
    } catch (error) {
      setConnection("error", error.message);
    } finally {
      demoNext.disabled = !demoHasNext;
      demoReset.disabled = false;
    }
  }

  // ---------- Video streams ----------
  function connectStream() { stream.src = `/stream/dining?t=${Date.now()}`; }
  function connectEntranceStream() { entranceStream.src = `/stream/entrance?t=${Date.now()}`; }

  stream.addEventListener("load", () => { overlay.hidden = true; });
  stream.addEventListener("error", () => {
    if (["completed", "stopped"].includes(processingState) || reconnectTimer !== null) return;
    overlay.hidden = false;
    overlayText.textContent = "Flux vidéo indisponible — nouvelle tentative…";
    reconnectTimer = setTimeout(() => { reconnectTimer = null; connectStream(); }, RECONNECT_MS);
  });
  entranceStream.addEventListener("load", () => { entrancePlaceholder.hidden = true; });
  entranceStream.addEventListener("error", () => {
    if (!entranceActive || processingState === "completed" || entranceReconnectTimer !== null) return;
    entrancePlaceholder.hidden = false;
    entrancePlaceholder.textContent = "Flux d’entrée indisponible — nouvelle tentative…";
    entranceReconnectTimer = setTimeout(() => { entranceReconnectTimer = null; connectEntranceStream(); }, RECONNECT_MS);
  });

  // ---------- History ----------
  const occupancyChart = TimeChart.create(byId("history-chart"), {
    maximum: 100,
    format: value => `${Math.round(value)} %`,
    series: [{key: "peak_occupancy_rate", name: "pic", color: "--chart-peak", thin: true}, {key: "occupancy_rate", name: "moyenne", color: "--accent"}],
  });
  const queueChart = TimeChart.create(byId("queue-chart"), {
    format: (value, exact) => Number(value).toLocaleString("fr-FR", {maximumFractionDigits: exact ? 1 : 0}),
    series: [{key: "average_queue", name: "personnes", color: "--accent"}],
  });

  function renderHistory(data) {
    const multiDay = Number(data.hours || 24) > 48;
    const points = (multiDay ? data.daily : data.hourly) || [];
    const by = multiDay ? "par jour" : "par heure";
    occupancyChart.set(points, multiDay, `Taux d’occupation ${by}`);
    queueChart.set(points, multiDay, `Personnes dans la file ${by}`);
    byId("history-empty").hidden = points.length > 0;

    const queue = data.queue_groups || {};
    byId("queue-totals").replaceChildren(...[
      ["Groupes passés par la file", queue.served || 0],
      ["Attente moyenne", queue.served ? formatWait(queue.average_wait_seconds) : "—"],
      ["Attente la plus longue", queue.served ? formatWait(queue.max_wait_seconds) : "—"],
    ].map(([name, value]) => {
      const pair = element("div");
      pair.append(element("dt", "", name), element("dd", "", value));
      return pair;
    }));

    const turnover = data.turnover || [];
    const most = Math.max(1, ...turnover.map(table => table.groups_served));
    byId("turnover-list").replaceChildren(...(turnover.length ? turnover.map(table => {
      const row = element("div", "turnover-row");
      const bar = element("i");
      bar.style.setProperty("--share", table.groups_served / most);
      row.append(element("strong", "", table.table_id), bar, element("span", "", plural(table.groups_served, "groupe")),
        element("span", "", table.average_visit_seconds ? formatWait(table.average_visit_seconds) : "—"));
      row.lastChild.title = "Durée moyenne d’une visite";
      return row;
    }) : [element("p", "empty-state", "Aucune rotation enregistrée.")]));

    const peaks = data.peak_hours || [];
    byId("peak-list").replaceChildren(...(peaks.length ? peaks.map(peak => {
      const row = element("div", "peak-row");
      row.append(element("strong", "", TimeChart.label(peak.bucket, Number(data.hours || 24) > 24)),
        element("span", "", `pic à ${Number(peak.peak_occupancy_rate).toFixed(0)} %`),
        element("span", "", `${peak.recommended_staff} staff conseillé${peak.recommended_staff > 1 ? "s" : ""}`));
      return row;
    }) : [element("p", "empty-state", "Pas encore de pic mesuré.")]));
  }

  async function pollHistory() {
    const hours = Number(byId("history-range").value || 24);
    byId("export-stats").href = `/api/operations/export.csv?hours=${hours}`;
    try { const response = await fetch(`/api/operations/history?hours=${hours}`, {cache: "no-store"}); if (response.ok) renderHistory(await response.json()); } catch (_error) { /* le direct reste disponible */ }
  }

  function redrawCharts() { occupancyChart.draw(); queueChart.draw(); }
  byId("history-range").addEventListener("change", pollHistory);
  window.addEventListener("resize", redrawCharts);
  document.addEventListener("rv:theme", redrawCharts);

  // ---------- Alert thresholds ----------
  const saveSettings = byId("save-settings");
  const settingsInputs = [...settingsForm.querySelectorAll("input")];
  const activeSettingsInputs = settingsInputs.filter(input => !demo || !input.closest("[data-live-only]"));

  async function openSettings() {
    const request = ++settingsRequest;
    settingsForm.reset();
    saveSettings.disabled = true;
    const message = byId("settings-message");
    message.textContent = "Chargement…";
    settingsDialog.showModal();
    try {
      const response = await fetch("/api/operations/settings", {cache: "no-store"});
      if (!response.ok) throw new Error("Settings unavailable");
      const saved = await response.json();
      if (request !== settingsRequest) return;
      for (const [key, value] of Object.entries(saved)) {
        const field = settingsForm.elements.namedItem(key);
        if (field) field.value = value;
      }
      message.textContent = "";
      saveSettings.disabled = false;
    } catch (_error) {
      if (request === settingsRequest) message.textContent = "Impossible de charger les seuils. Fermez puis rouvrez cette fenêtre.";
    }
  }

  settingsForm.addEventListener("submit", async event => {
    event.preventDefault();
    if (saveSettings.disabled) return;
    const request = ++settingsRequest;
    saveSettings.disabled = true;
    const payload = Object.fromEntries(activeSettingsInputs.map(input => [input.name, input.valueAsNumber]));
    const message = byId("settings-message");
    message.textContent = "Enregistrement…";
    try {
      const response = await fetch("/api/operations/settings", {method: "PUT", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)});
      const result = await response.json();
      if (!response.ok) {
        const details = Array.isArray(result.detail)
          ? result.detail.map(item => `${item.loc?.at(-1)} : ${item.msg}`).join(", ")
          : result.detail;
        throw new Error(details || "Paramètres invalides");
      }
      if (request !== settingsRequest) return;
      message.textContent = result.restart_required ? "Seuils enregistrés. Redémarrez le site pour les réglages des caméras." : "Seuils enregistrés et appliqués.";
      await pollOperations();
    } catch (error) {
      if (request === settingsRequest) message.textContent = error.message;
    } finally {
      if (request === settingsRequest) saveSettings.disabled = false;
    }
  });

  byId("settings-button").addEventListener("click", openSettings);
  byId("settings-close").addEventListener("click", () => settingsDialog.close());
  byId("settings-cancel").addEventListener("click", () => settingsDialog.close());

  // ---------- Start ----------
  setFullscreenState(false);
  renderSound();
  showView();
  if (demo) {
    byId("demo-controls").hidden = false;
    setText("settings-intro", "Les seuils s’appliquent au scénario jusqu’à l’arrêt de la simulation.");
    stream.alt = "Image de référence de la salle";
    stream.src = "/static/restaurant-analysis-thumbnail.png";
    for (const field of settingsInputs) {
      if (!activeSettingsInputs.includes(field)) field.disabled = true;
    }
    demoNext.addEventListener("click", () => loadDemo("next"));
    demoReset.addEventListener("click", () => loadDemo("reset"));
    loadDemo().then(pollHistory);
  } else {
    connectStream();
    loadPolygons();
    pollStatus();
    pollHistory();
    setInterval(pollStatus, STATUS_MS);
    setInterval(pollHistory, HISTORY_MS);
  }
})();
