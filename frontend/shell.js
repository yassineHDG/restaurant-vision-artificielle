"use strict";
// Shared by every page: theme button and clock.
(function () {
  const root = document.documentElement;
  const button = document.getElementById("theme-button");
  const system = window.matchMedia("(prefers-color-scheme: dark)");
  const isDark = () => root.dataset.theme ? root.dataset.theme === "dark" : system.matches;

  function describe() {
    const next = isDark() ? "clair" : "sombre";
    button.title = `Passer au thème ${next}`;
    button.lastElementChild.textContent = `Thème ${next}`;
    document.dispatchEvent(new CustomEvent("rv:theme"));
  }

  button.addEventListener("click", () => {
    root.dataset.theme = isDark() ? "light" : "dark";
    try { localStorage.setItem("rv-theme", root.dataset.theme); } catch (_error) { /* thème gardé pour cette visite */ }
    describe();
  });
  system.addEventListener("change", describe);
  describe();

  const clock = document.getElementById("live-clock");
  const format = new Intl.DateTimeFormat("fr-FR", {hour: "2-digit", minute: "2-digit"});
  function tick() {
    const now = new Date();
    clock.dateTime = now.toISOString();
    clock.textContent = format.format(now);
  }
  tick();
  setInterval(tick, 1000);
})();
