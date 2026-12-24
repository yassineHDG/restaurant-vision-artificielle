// Zoom on the entrance camera: frame the calibrated queue zone, wheel zoom at the
// cursor, drag to pan, double-click to toggle, full screen. Standalone: does not
// touch app.js, only transforms the <img id="entrance-stream"> inside its frame.
(function () {
  const frame = document.querySelector(".entrance-video");
  const image = document.getElementById("entrance-stream");
  if (!frame || !image) return;

  const MIN_SCALE = 1;
  const MAX_SCALE = 8;
  let scale = 1;
  let tx = 0;
  let ty = 0;
  let queueBox = null;          // normalized [x0, y0, x1, y1] of the queue polygon
  let followQueue = false;      // re-frame the queue after resize / full screen
  let drag = null;

  const toolbar = document.createElement("div");
  toolbar.className = "zoom-toolbar";
  toolbar.innerHTML = `
    <button type="button" data-zoom="queue" title="Cadrer la zone d'attente (double-clic)">Cadrer la file</button>
    <button type="button" data-zoom="in" title="Zoomer">+</button>
    <button type="button" data-zoom="out" title="Dézoomer">−</button>
    <button type="button" data-zoom="reset" title="Vue d'ensemble">⟲</button>
    <button type="button" data-zoom="full" title="Plein écran">⛶</button>
    <span class="zoom-level" aria-live="polite">×1.0</span>`;
  frame.appendChild(toolbar);
  const level = toolbar.querySelector(".zoom-level");
  const queueButton = toolbar.querySelector('[data-zoom="queue"]');

  function apply() {
    image.style.transform = `translate(${tx}px, ${ty}px) scale(${scale})`;
    level.textContent = `×${scale.toFixed(1)}`;
    frame.classList.toggle("is-zoomed", scale > 1.01);
    queueButton.classList.toggle("is-active", followQueue);
  }

  function clampTranslation() {
    const width = frame.clientWidth;
    const height = frame.clientHeight;
    tx = Math.min(0, Math.max(width - width * scale, tx));
    ty = Math.min(0, Math.max(height - height * scale, ty));
  }

  function zoomAt(newScale, x, y) {
    newScale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, newScale));
    const px = (x - tx) / scale;
    const py = (y - ty) / scale;
    scale = newScale;
    tx = x - scale * px;
    ty = y - scale * py;
    if (scale <= 1.001) { scale = 1; tx = 0; ty = 0; }
    clampTranslation();
    apply();
  }

  function reset() {
    followQueue = false;
    scale = 1; tx = 0; ty = 0;
    apply();
  }

  // Displayed picture inside the element (object-fit: contain letterboxes it).
  function contentRect() {
    const width = frame.clientWidth;
    const height = frame.clientHeight;
    const naturalWidth = image.naturalWidth || 16;
    const naturalHeight = image.naturalHeight || 9;
    const fit = Math.min(width / naturalWidth, height / naturalHeight);
    const shownWidth = naturalWidth * fit;
    const shownHeight = naturalHeight * fit;
    return { x: (width - shownWidth) / 2, y: (height - shownHeight) / 2, width: shownWidth, height: shownHeight };
  }

  function frameQueue() {
    if (!queueBox) return;
    const content = contentRect();
    const margin = 0.12;
    const [x0, y0, x1, y1] = queueBox;
    const boxWidth = Math.max(0.02, x1 - x0) * (1 + 2 * margin);
    const boxHeight = Math.max(0.02, y1 - y0) * (1 + 2 * margin);
    const centerX = content.x + ((x0 + x1) / 2) * content.width;
    const centerY = content.y + ((y0 + y1) / 2) * content.height;
    const target = Math.min(frame.clientWidth / (boxWidth * content.width),
                            frame.clientHeight / (boxHeight * content.height));
    scale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, target));
    tx = frame.clientWidth / 2 - scale * centerX;
    ty = frame.clientHeight / 2 - scale * centerY;
    clampTranslation();
    followQueue = true;
    apply();
  }

  async function loadQueueBox() {
    try {
      const config = await fetch("/api/calibration").then(response => response.json());
      const entrance = (config.cameras || []).find(camera => camera.role === "entrance");
      const polygon = entrance && entrance.regions && entrance.regions.queue_polygon;
      if (polygon && polygon.length >= 3) {
        const xs = polygon.map(point => point[0]);
        const ys = polygon.map(point => point[1]);
        queueBox = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
        queueButton.disabled = false;
      } else {
        queueButton.disabled = true;
        queueButton.title = "Zone d'attente non calibrée";
      }
    } catch (error) {
      queueButton.disabled = true;
    }
  }

  async function toggleFullscreen() {
    if (document.fullscreenElement === frame) return document.exitFullscreen();
    if (frame.requestFullscreen) {
      try { await frame.requestFullscreen(); return; } catch (error) { /* fallback below */ }
    }
    frame.classList.toggle("is-fullscreen-fallback");
    requestAnimationFrame(() => (followQueue ? frameQueue() : reset()));
  }

  toolbar.addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button) return;
    const action = button.dataset.zoom;
    const centerX = frame.clientWidth / 2;
    const centerY = frame.clientHeight / 2;
    if (action === "queue") (followQueue ? reset() : frameQueue());
    else if (action === "in") { followQueue = false; zoomAt(scale * 1.4, centerX, centerY); }
    else if (action === "out") { followQueue = false; zoomAt(scale / 1.4, centerX, centerY); }
    else if (action === "reset") reset();
    else if (action === "full") toggleFullscreen();
  });

  frame.addEventListener("wheel", event => {
    if (frame.querySelector(".entrance-placeholder:not([hidden])")) return;
    event.preventDefault();
    const rect = frame.getBoundingClientRect();
    followQueue = false;
    zoomAt(scale * (event.deltaY < 0 ? 1.15 : 1 / 1.15), event.clientX - rect.left, event.clientY - rect.top);
  }, { passive: false });

  frame.addEventListener("pointerdown", event => {
    if (scale <= 1 || event.target.closest(".zoom-toolbar")) return;
    drag = { x: event.clientX, y: event.clientY, tx, ty };
    frame.setPointerCapture(event.pointerId);
    frame.classList.add("is-dragging");
  });
  frame.addEventListener("pointermove", event => {
    if (!drag) return;
    followQueue = false;
    tx = drag.tx + event.clientX - drag.x;
    ty = drag.ty + event.clientY - drag.y;
    clampTranslation();
    apply();
  });
  const endDrag = () => { drag = null; frame.classList.remove("is-dragging"); };
  frame.addEventListener("pointerup", endDrag);
  frame.addEventListener("pointercancel", endDrag);

  frame.addEventListener("dblclick", event => {
    if (event.target.closest(".zoom-toolbar")) return;
    followQueue ? reset() : frameQueue();
  });

  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && frame.classList.contains("is-fullscreen-fallback")) {
      frame.classList.remove("is-fullscreen-fallback");
      requestAnimationFrame(() => (followQueue ? frameQueue() : reset()));
    }
  });
  document.addEventListener("fullscreenchange", () => {
    frame.classList.toggle("is-fullscreen", document.fullscreenElement === frame);
    requestAnimationFrame(() => (followQueue ? frameQueue() : reset()));
  });
  window.addEventListener("resize", () => { if (!frame.clientWidth) return; if (followQueue) frameQueue(); else if (scale > 1) { clampTranslation(); apply(); } });
  image.addEventListener("load", () => { if (followQueue && !image.dataset.framed) { image.dataset.framed = "1"; frameQueue(); } });

  loadQueueBox();
  apply();
})();
