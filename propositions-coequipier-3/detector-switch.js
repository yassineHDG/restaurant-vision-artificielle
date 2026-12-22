// Detector switch: choose live between YOLO26 (pre-trained) and our Faster R-CNN,
// and show the side-by-side benchmark written by scripts/compare_detectors.py.
(function () {
  const group = document.getElementById("detector-switch");
  const body = document.getElementById("detector-body");
  const badge = document.getElementById("detector-badge");
  if (!group) return;
  const buttons = Array.from(group.querySelectorAll("button[data-detector]"));
  const message = document.createElement("p");
  message.className = "detector-message";
  message.setAttribute("role", "status");
  let liveTimings = {};

  function render(info) {
    if (!info || !info.detectors) return;
    for (const button of buttons) {
      const detector = info.detectors.find(item => item.id === button.dataset.detector);
      const active = info.active === button.dataset.detector;
      button.setAttribute("aria-checked", active ? "true" : "false");
      button.disabled = !detector || !detector.ready;
      if (detector && !detector.ready) button.title = "Pas encore entraîné : lancez ENTRAINER_FASTER_RCNN.bat";
      liveTimings[button.dataset.detector] = detector ? detector.ms_per_frame : null;
    }
    const live = document.getElementById("detector-live");
    if (live) live.textContent = liveText(info.active);
  }

  function liveText(active) {
    const ms = liveTimings[active];
    const name = active === "frcnn" ? "Faster R-CNN" : "YOLO26";
    return ms ? `En direct : ${name}, ${ms} ms par image.` : `En direct : ${name}.`;
  }

  async function refresh() {
    try {
      render(await fetch("/api/detectors").then(response => response.json()));
    } catch (error) { /* server restarting */ }
  }

  async function choose(name) {
    group.classList.add("is-busy");
    message.textContent = name === "frcnn" ? "Chargement de Faster R-CNN…" : "";
    try {
      const response = await fetch(`/api/detectors/${name}`, { method: "POST" });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || response.statusText);
      message.textContent = "";
      render(payload);
    } catch (error) {
      message.textContent = `Changement impossible : ${error.message}`;
    } finally {
      group.classList.remove("is-busy");
    }
  }

  for (const button of buttons) {
    button.addEventListener("click", () => {
      if (button.getAttribute("aria-checked") !== "true") choose(button.dataset.detector);
    });
  }

  function cell(text, className) {
    const element = document.createElement("td");
    element.textContent = text === undefined || text === null ? "—" : text;
    if (className) element.className = className;
    return element;
  }

  const ROWS = [
    ["AP50 détection", "detection", "ap50", "high"],
    ["Rappel (conf. en direct)", "detection", "recall_live", "high"],
    ["MOTA suivi entrée", "tracking", "mota", "high"],
    ["IDF1", "tracking", "idf1", "high"],
    ["Changements d’ID", "tracking", "num_switches", "low"],
    ["ms par image (2 caméras)", "speed", "ms_per_frame", "low"],
    ["Tient 2 caméras à 10 FPS", "speed", "two_cameras_at_10fps", null],
  ];

  async function loadReport() {
    let report;
    try {
      report = await fetch("/api/detectors/report").then(response => response.json());
    } catch (error) {
      return;
    }
    if (!report || report.state !== "trained" || !report.detectors) return;
    const yolo = report.detectors.yolo || {};
    const frcnn = report.detectors.frcnn || {};
    badge.textContent = "Entraîné";
    badge.classList.add("is-trained");
    body.replaceChildren();
    const intro = document.createElement("p");
    intro.textContent = `Mêmes ${report.clips.length} clips CAVIAR de test, jamais vus à l’entraînement, même tracker et mêmes règles de file. Résultats du ${report.created_at.replace("T", " à ")} sur ${report.gpu}.`;
    const table = document.createElement("table");
    table.className = "forecast-table";
    const head = document.createElement("tr");
    for (const label of ["Mesure", "YOLO26 (pré-entraîné)", "Faster R-CNN (le nôtre)"]) {
      const th = document.createElement("th");
      th.textContent = label;
      head.appendChild(th);
    }
    table.appendChild(head);
    for (const [label, section, key, better] of ROWS) {
      const a = (yolo[section] || {})[key];
      const b = (frcnn[section] || {})[key];
      const format = value => value === true ? "oui" : value === false ? "non" : value;
      let bestA = false, bestB = false;
      if (better && typeof a === "number" && typeof b === "number" && a !== b) {
        bestA = better === "high" ? a > b : a < b;
        bestB = !bestA;
      }
      const row = document.createElement("tr");
      row.append(cell(label), cell(format(a), bestA ? "is-best" : ""), cell(format(b), bestB ? "is-best" : ""));
      table.appendChild(row);
    }
    const training = frcnn.training || {};
    const note = document.createElement("p");
    note.textContent = `Faster R-CNN : tête de détection entraînée à partir de zéro sur CrowdHuman + CAVIAR (backbone ResNet-50 ImageNet). Validation CrowdHuman : AP50 ${training.ap50 ?? "—"}, meilleure époque ${training.epoch ?? "—"}.`;
    const live = document.createElement("p");
    live.id = "detector-live";
    body.append(intro, table, note, live, message);
    refresh();
  }

  body.appendChild(message);
  refresh();
  loadReport();
  setInterval(refresh, 5000);
})();
