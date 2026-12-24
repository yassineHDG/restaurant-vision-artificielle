// Detector switch: choose live between YOLO26 (pre-trained) and our Faster R-CNN,
// and show the side-by-side benchmark written by scripts/compare_detectors.py.
(function () {
  const buttons = [...document.querySelectorAll("button[data-detector]")];
  const messages = [...document.querySelectorAll(".detector-message")];
  const body = document.getElementById("detector-body");
  if (!buttons.length || document.body.dataset.demo === "true") return;

  function say(text) { for (const node of messages) node.textContent = text; }

  function render(info) {
    if (!info || !info.detectors) return;
    for (const button of buttons) {
      const detector = info.detectors.find(item => item.id === button.dataset.detector);
      button.setAttribute("aria-checked", String(info.active === button.dataset.detector));
      button.disabled = !detector || !detector.ready;
      button.title = detector && !detector.ready ? "Pas encore entraîné : lancez ENTRAINER_FASTER_RCNN.bat" : "";
    }
    for (const node of document.querySelectorAll("[data-timing]")) {
      const detector = info.detectors.find(item => item.id === node.dataset.timing);
      const active = info.active === node.dataset.timing;
      const speed = detector && detector.ms_per_frame ? `${String(detector.ms_per_frame).replace(".", ",")} ms par image` : "";
      node.textContent = !detector || !detector.ready ? "Pas encore entraîné" : active ? `Actif${speed ? `, ${speed}` : ""}` : speed;
    }
  }

  async function refresh() {
    try { render(await fetch("/api/detectors").then(response => response.json())); } catch (error) { /* server restarting */ }
  }

  async function choose(name) {
    for (const button of buttons) button.disabled = true;
    say(name === "frcnn" ? "Chargement de Faster R-CNN…" : "Chargement de YOLO26…");
    try {
      const response = await fetch(`/api/detectors/${name}`, {method: "POST"});
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || response.statusText);
      say("");
      render(payload);
    } catch (error) {
      say(`Changement impossible : ${error.message}`);
      refresh();
    }
  }

  for (const button of buttons) {
    button.addEventListener("click", () => {
      if (button.getAttribute("aria-checked") !== "true") choose(button.dataset.detector);
    });
  }

  const percent = value => `${(value * 100).toFixed(1).replace(".", ",")} %`;
  const ROWS = [
    ["Personnes bien détectées (AP50)", "detection", "ap50", "high", percent],
    ["Personnes trouvées en direct (rappel)", "detection", "recall_live", "high", percent],
    ["Suivi des personnes (MOTA)", "tracking", "mota", "high", percent],
    ["Même identité gardée (IDF1)", "tracking", "idf1", "high", percent],
    ["Changements d’identité", "tracking", "num_switches", "low", value => String(value)],
    ["Temps par image, deux caméras", "speed", "ms_per_frame", "low", value => `${String(value).replace(".", ",")} ms`],
    ["Tient deux caméras à 10 images/s", "speed", "two_cameras_at_10fps", null, value => value ? "oui" : "non"],
  ];

  function cell(value, other, better, format) {
    const node = document.createElement("td");
    if (value === undefined || value === null) { node.textContent = "—"; return node; }
    node.textContent = format(value);
    if (better && value !== other && (better === "high" ? value > other : value < other)) node.className = "is-best";
    if (format === percent) {
      const bar = document.createElement("i");
      bar.className = "meter";
      bar.style.setProperty("--share", Math.max(0, Math.min(1, value)));
      node.append(bar);
    }
    return node;
  }

  async function loadReport() {
    let report;
    try { report = await fetch("/api/detectors/report").then(response => response.json()); } catch (error) { return; }
    if (!report || report.state !== "trained" || !report.detectors) return;
    const yolo = report.detectors.yolo || {};
    const frcnn = report.detectors.frcnn || {};
    const title = document.createElement("h3");
    title.textContent = "Comparaison à l’entrée";
    const intro = document.createElement("p");
    intro.textContent = `Les deux modèles sur les mêmes ${report.clips.length} vidéos d’entrée de magasin (CAVIAR), jamais vues à l’entraînement. Le meilleur résultat est en gras.`;
    const table = document.createElement("table");
    table.innerHTML = "<thead><tr><th scope=\"col\">Mesure</th><th scope=\"col\">YOLO26</th><th scope=\"col\">Faster R-CNN</th></tr></thead><tbody></tbody>";
    for (const [label, section, key, better, format] of ROWS) {
      const a = (yolo[section] || {})[key];
      const b = (frcnn[section] || {})[key];
      const head = document.createElement("th");
      head.scope = "row";
      head.textContent = label;
      const row = document.createElement("tr");
      row.append(head, cell(a, b, better, format), cell(b, a, better, format));
      table.tBodies[0].append(row);
    }
    const note = document.createElement("p");
    note.className = "note";
    note.textContent = `Mesuré le ${new Date(report.created_at).toLocaleDateString("fr-FR")} sur ${report.gpu}. Ce test porte sur l’entrée, pas sur la salle.`;
    body.replaceChildren(title, intro, table, note);
  }

  refresh();
  loadReport();
  setInterval(refresh, 5000);
})();
