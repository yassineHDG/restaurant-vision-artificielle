"use strict";
// Small time charts on canvas: time on the x axis, a break when measures are missing,
// and the exact value under the pointer.
window.TimeChart = (function () {
  const HEIGHT = 220;
  const PAD = {left: 44, right: 12, top: 14, bottom: 28};

  function label(bucket, multiDay, long) {
    const date = new Date(bucket.length <= 10 ? `${bucket}T12:00:00` : bucket);
    if (Number.isNaN(date.getTime())) return bucket;
    const day = date.toLocaleDateString("fr-FR", {day: "2-digit", month: "2-digit"});
    if (bucket.length <= 10) return day;
    const time = date.toLocaleTimeString("fr-FR", {hour: "2-digit", minute: "2-digit"});
    return multiDay || long ? `${day}, ${time}` : time;
  }

  function create(canvas, {series, format, maximum}) {
    const tip = canvas.parentElement.querySelector(".chart-tip");
    let points = [];
    let multiDay = false;
    let hover = null;
    let positions = [];

    const color = name => getComputedStyle(canvas).getPropertyValue(name).trim();

    function draw() {
      const width = Math.floor(canvas.parentElement.clientWidth);
      if (!width || !points.length) return;
      const ratio = Math.min(2, window.devicePixelRatio || 1);
      canvas.width = width * ratio;
      canvas.height = HEIGHT * ratio;
      canvas.style.height = `${HEIGHT}px`;
      const context = canvas.getContext("2d");
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      context.clearRect(0, 0, width, HEIGHT);
      const plotWidth = width - PAD.left - PAD.right;
      const plotHeight = HEIGHT - PAD.top - PAD.bottom;
      const times = points.map(point => new Date(point.bucket.length <= 10 ? `${point.bucket}T12:00:00` : point.bucket).getTime());
      const step = multiDay ? 86400000 : 3600000;
      const span = times[times.length - 1] - times[0];
      const top = maximum || Math.max(4, Math.ceil(Math.max(...points.flatMap(point => series.map(item => point[item.key]))) / 4) * 4);
      const y = value => PAD.top + plotHeight * (1 - Math.min(top, Math.max(0, value)) / top);
      positions = times.map(time => PAD.left + (span ? (time - times[0]) / span : 0.5) * plotWidth);

      context.font = `12px ${getComputedStyle(canvas).fontFamily}`;
      context.textBaseline = "middle";
      context.lineWidth = 1;
      for (let index = 0; index <= 4; index += 1) {
        const value = top * index / 4;
        context.strokeStyle = color("--line");
        context.beginPath(); context.moveTo(PAD.left, y(value)); context.lineTo(width - PAD.right, y(value)); context.stroke();
        context.fillStyle = color("--muted");
        context.textAlign = "right";
        context.fillText(format(value), PAD.left - 8, y(value));
      }
      context.textBaseline = "alphabetic";
      const count = Math.min(points.length, width > 600 ? 5 : 3);
      let lastRight = -Infinity;
      for (let index = 0; index < count; index += 1) {
        const at = count === 1 ? 0 : Math.round(index * (points.length - 1) / (count - 1));
        const text = label(points[at].bucket, false);
        const half = context.measureText(text).width / 2;
        const x = Math.min(width - PAD.right - half, Math.max(PAD.left + half, positions[at]));
        if (x - half < lastRight + 10) continue;
        lastRight = x + half;
        context.textAlign = "center";
        context.fillText(text, x, HEIGHT - 8);
      }

      for (const item of series) {
        context.strokeStyle = color(item.color);
        context.fillStyle = color(item.color);
        context.lineWidth = item.thin ? 1.5 : 2.5;
        context.setLineDash(item.thin ? [4, 4] : []);
        context.lineJoin = "round";
        context.beginPath();
        points.forEach((point, index) => {
          const joined = index > 0 && times[index] - times[index - 1] <= step * 1.5;
          context[joined ? "lineTo" : "moveTo"](positions[index], y(point[item.key]));
        });
        context.stroke();
        context.setLineDash([]);
        points.forEach((point, index) => {      // a lone measure has no line: show a dot
          const before = index > 0 && times[index] - times[index - 1] <= step * 1.5;
          const after = index + 1 < points.length && times[index + 1] - times[index] <= step * 1.5;
          if ((before || after) && index !== hover) return;
          context.beginPath(); context.arc(positions[index], y(point[item.key]), item.thin ? 3 : 4, 0, Math.PI * 2); context.fill();
        });
      }
      if (hover !== null && points[hover]) {
        context.strokeStyle = color("--muted");
        context.lineWidth = 1;
        context.beginPath(); context.moveTo(positions[hover], PAD.top); context.lineTo(positions[hover], HEIGHT - PAD.bottom); context.stroke();
        tip.textContent = `${label(points[hover].bucket, multiDay, true)} : ${series.map(item => `${item.name} ${format(points[hover][item.key], true)}`).join(", ")}`;
        tip.hidden = false;
        tip.style.left = `${Math.min(width - tip.offsetWidth - 4, Math.max(4, positions[hover] - tip.offsetWidth / 2))}px`;
      } else tip.hidden = true;
    }

    canvas.addEventListener("pointermove", event => {
      if (!positions.length) return;
      const x = event.clientX - canvas.getBoundingClientRect().left;
      const nearest = positions.reduce((best, position, index) => Math.abs(position - x) < Math.abs(positions[best] - x) ? index : best, 0);
      if (nearest !== hover) { hover = nearest; draw(); }
    });
    canvas.addEventListener("pointerleave", () => { hover = null; draw(); });

    return {
      draw,
      set(nextPoints, isMultiDay, description) {
        points = nextPoints;
        multiDay = isMultiDay;
        if (hover !== null && hover >= points.length) hover = null;
        canvas.parentElement.hidden = !points.length;
        canvas.setAttribute("aria-label", description);
        draw();
      },
    };
  }

  return {create, label};
})();
