// Phase 4 card: show the trained forecasting models and how they compare with their
// baselines. These are evaluation results on SIMULATED days, not live predictions.
(function () {
  const body = document.getElementById("forecast-body");
  const badge = document.getElementById("forecast-badge");
  if (!body) return;
  const LABELS = {
    arrivals: "Arrivées / 15 min",
    remaining_dining: "Temps restant à table",
    remaining_ready: "Avant table prête",
    cleaning: "Nettoyage",
    wait_to_seat: "Attente avant placement",
  };
  const MODEL_NAMES = {
    baseline: "référence",
    ridge: "Ridge",
    random_forest: "Random Forest",
    hist_gradient_boosting: "Gradient Boosting",
  };

  function cell(text, className) {
    const element = document.createElement("td");
    element.textContent = text;
    if (className) element.className = className;
    return element;
  }

  async function load() {
    let report;
    try {
      report = await fetch("/api/forecast/report").then(response => response.json());
    } catch (error) {
      return;
    }
    if (!report || report.state !== "trained" || !report.tasks.length) return;
    badge.textContent = "Entraîné (simulation)";
    badge.classList.add("is-trained");
    const title = document.createElement("h3");
    title.textContent = "Modèles entraînés";
    const note = document.createElement("p");
    note.textContent = `${report.days} jours simulés, test sur ${report.split_days.test || "?"} jours jamais vus. Erreur moyenne (MAE), plus bas = mieux.`;
    const table = document.createElement("table");
    table.className = "forecast-table";
    const head = document.createElement("tr");
    for (const label of ["Prévision", "Référence", "Modèle retenu", "Erreur vs réf."]) {
      const th = document.createElement("th");
      th.textContent = label;
      head.appendChild(th);
    }
    table.appendChild(head);
    for (const task of report.tasks) {
      const row = document.createElement("tr");
      const unit = task.unit === "min" ? " min" : "";
      row.append(
        cell(LABELS[task.task] || task.task),
        cell(`${task.baseline_test_mae}${unit}`),
        cell(`${task.chosen_test_mae}${unit} · ${MODEL_NAMES[task.chosen] || task.chosen}`),
        cell(task.chosen === "baseline" ? "—" : `${task.gain_vs_baseline_pct > 0 ? "−" : "+"}${Math.abs(task.gain_vs_baseline_pct)} %`,
             task.gain_vs_baseline_pct > 0 ? "is-better" : ""),
      );
      table.appendChild(row);
    }
    const caveat = document.createElement("span");
    caveat.className = "deliverable";
    caveat.textContent = "Données simulées : valide la méthode, pas un restaurant réel";
    body.replaceChildren(title, note, table, caveat);
  }

  load();
  setInterval(load, 60000);
})();
