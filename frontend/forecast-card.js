// Forecast panel: the trained forecasting models against their baselines.
// These are evaluation results on SIMULATED days, not live predictions.
(function () {
  const body = document.getElementById("forecast-body");
  const badge = document.getElementById("forecast-badge");
  if (!body || document.body.dataset.demo === "true") return;
  const LABELS = {
    arrivals: "Arrivées par quart d’heure",
    remaining_dining: "Temps restant à table",
    remaining_ready: "Temps avant table prête",
    cleaning: "Durée de nettoyage",
    wait_to_seat: "Attente avant placement",
  };
  const MODEL_NAMES = {
    baseline: "Référence simple",
    ridge: "Ridge",
    random_forest: "Random Forest",
    hist_gradient_boosting: "Gradient Boosting",
  };

  function gain(task) {
    const value = task.chosen === "baseline" ? 0 : Number(task.gain_vs_baseline_pct);
    if (Math.abs(value) < 0.05) return ["identique", ""];
    const text = `${String(Math.abs(value)).replace(".", ",")} % ${value > 0 ? "de moins" : "de plus"}`;
    return [text, value > 0 ? "is-best" : ""];
  }

  async function load() {
    let report;
    try { report = await fetch("/api/forecast/report").then(response => response.json()); } catch (error) { return; }
    if (!report || report.state !== "trained" || !report.tasks.length) return;
    badge.textContent = "Données simulées";
    badge.dataset.state = "demo";
    const note = document.createElement("p");
    note.textContent = `Entraînés sur ${report.days} jours simulés, testés sur ${report.split_days.test || "?"} jours jamais vus. Ces résultats valident la méthode, pas un vrai restaurant.`;
    const table = document.createElement("table");
    table.innerHTML = "<thead><tr><th scope=\"col\">Prévision</th><th scope=\"col\">Modèle retenu</th><th scope=\"col\">Erreur moyenne</th><th scope=\"col\">Face à la référence simple</th></tr></thead><tbody></tbody>";
    for (const task of report.tasks) {
      const [text, className] = gain(task);
      const row = document.createElement("tr");
      const head = document.createElement("th");
      head.scope = "row";
      head.textContent = LABELS[task.task] || task.task;
      row.append(head);
      for (const [value, style] of [
        [MODEL_NAMES[task.chosen] || task.chosen, ""],
        [`${Number(task.chosen_test_mae).toFixed(1).replace(".", ",")} ${task.unit === "min" ? "min" : "pers."}`, ""],
        [text, className],
      ]) {
        const node = document.createElement("td");
        node.textContent = value;
        node.className = style;
        row.append(node);
      }
      table.tBodies[0].append(row);
    }
    body.replaceChildren(note, table);
  }

  load();
  setInterval(load, 60000);
})();
