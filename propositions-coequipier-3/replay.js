// Rewind: look again at the last minutes exactly as the model drew them.
// Standalone: shows recorded frames over the live <img>, which keeps running underneath.
(function () {
  if (document.body.dataset.demo === "true") return;
  const NAMES = { yolo: "YOLO26", frcnn: "Faster R-CNN" };
  const REFRESH_MS = 5000;

  function setup(cameraId, live, place) {
    if (!live) return;
    const image = document.createElement("img");
    image.className = "replay-image";
    image.alt = "Image enregistrée avec les détections";
    image.hidden = true;
    live.after(image);

    const bar = document.createElement("div");
    bar.className = "replay-bar";
    bar.setAttribute("role", "group");
    bar.setAttribute("aria-label", "Retour en arrière sur la vidéo analysée");
    bar.hidden = true;
    bar.innerHTML = `
      <button type="button" data-step="-10" aria-label="Reculer de 10 secondes">−10 s</button>
      <button type="button" data-play>Pause</button>
      <button type="button" data-step="10" aria-label="Avancer de 10 secondes">+10 s</button>
      <input type="range" min="0" max="0" step="0.2" value="0" aria-label="Moment de la vidéo">
      <button type="button" class="replay-live" aria-pressed="true">Direct</button>
      <span class="replay-info"></span>`;
    place(bar);
    const slider = bar.querySelector("input");
    const play = bar.querySelector("[data-play]");
    const liveButton = bar.querySelector(".replay-live");
    const text = bar.querySelector(".replay-info");

    let info = null;       // what the server keeps
    let moment = null;     // null = live
    let playing = false;
    let request = 0;       // only the newest answer is shown
    let busy = false;
    let last = 0;          // clock of the previous playback tick

    const clock = seconds => new Date(seconds * 1000).toLocaleTimeString("fr-FR");
    const ago = seconds => seconds < 60 ? `${Math.round(seconds)} s` : `${Math.floor(seconds / 60)} min ${Math.round(seconds % 60)} s`;

    function render(detector) {
      const replaying = moment !== null;
      liveButton.setAttribute("aria-pressed", replaying ? "false" : "true");
      play.textContent = replaying && !playing ? "Lecture" : "Pause";
      if (!info || !info.available) return;
      slider.min = info.start;
      slider.max = info.end;
      slider.value = replaying ? moment : info.end;
      const kept = ago(info.end - info.start);
      if (!replaying) {
        text.textContent = `En direct. Retour possible : ${kept}.`;
        slider.setAttribute("aria-valuetext", "En direct");
        return;
      }
      const label = `${clock(moment)} (il y a ${ago(Math.max(0, info.end - moment))})`;
      slider.setAttribute("aria-valuetext", label);
      if (detector) text.textContent = `Replay de ${label}, détecteur : ${NAMES[detector] || detector}. Les chiffres autour restent en direct.`;
    }

    async function show(target) {
      const mine = ++request;
      busy = true;
      try {
        const response = await fetch(`/api/replay/${cameraId}/frame?t=${target.toFixed(3)}`);
        if (!response.ok) throw new Error(response.statusText);
        const url = URL.createObjectURL(await response.blob());
        if (mine !== request || moment === null) { URL.revokeObjectURL(url); return; }
        const previous = image.src;
        image.src = url;
        image.hidden = false;
        if (previous.startsWith("blob:")) URL.revokeObjectURL(previous);
        render(response.headers.get("X-Detector"));
      } catch (error) {
        if (mine === request && moment !== null) { playing = false; render(); text.textContent = "Cette image n’est plus disponible."; }
      } finally {
        if (mine === request) busy = false;
      }
    }

    function goTo(target, keepPlaying) {
      if (!info || !info.available) return;
      moment = Math.min(info.end, Math.max(info.start, target));
      playing = keepPlaying;
      last = performance.now();
      render();
      show(moment);
    }

    function goLive() {
      request += 1;
      busy = false;
      moment = null;
      playing = false;
      image.hidden = true;
      render();
    }

    async function refresh() {
      try {
        info = await fetch(`/api/replay/${cameraId}`).then(response => response.json());
      } catch (error) { return; }     // server restarting
      bar.hidden = !info.available;
      if (!info.available) { if (moment !== null) goLive(); return; }
      if (moment !== null && moment < info.start) goTo(info.start, playing);
      else if (moment === null) render();
      else { slider.min = info.start; slider.max = info.end; slider.value = moment; }
    }

    for (const button of bar.querySelectorAll("[data-step]")) {
      button.addEventListener("click", async () => {
        const step = Number(button.dataset.step);
        if (moment === null) {
          if (step > 0) return;
          await refresh();
          goTo(info.end + step, true);
        } else if (moment + step >= info.end) goLive();
        else goTo(moment + step, playing);
      });
    }
    play.addEventListener("click", async () => {
      if (moment === null) { await refresh(); goTo(info.end, false); }
      else goTo(moment, !playing);
    });
    liveButton.addEventListener("click", goLive);
    slider.addEventListener("input", () => goTo(Number(slider.value), false));

    setInterval(() => {
      if (moment === null || !playing) return;
      const now = performance.now();
      if (busy) return;               // slow answer: catch up on the next tick
      moment += (now - last) / 1000;
      last = now;
      if (moment >= info.end) { refresh(); moment = Math.min(moment, info.end); }
      show(moment);
    }, 200);

    // the entrance picture can be zoomed: the recorded one follows
    new MutationObserver(() => { image.style.transform = live.style.transform; })
      .observe(live, { attributes: true, attributeFilter: ["style"] });
    refresh();
    setInterval(refresh, REFRESH_MS);
  }

  const mainFrame = document.querySelector(".video-frame");
  setup("dining", document.getElementById("stream"), bar => mainFrame.after(bar));
  setup("entrance", document.getElementById("entrance-stream"), bar => document.querySelector(".queue-live-panel .phase-content").append(bar));
})();
