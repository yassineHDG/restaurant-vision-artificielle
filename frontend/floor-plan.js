"use strict";
// Floor plan: every table at its place in the camera picture, straightened into a
// readable plan. Chairs fill up with the guests counted by the model.
window.FloorPlan = (function () {
  const SVG_NS = "http://www.w3.org/2000/svg";
  const ROOM = {width: 470, height: 400};
  const GAP = 10;        // minimum space between two tables, chairs included
  const CHAIR = {length: 24, depth: 9, offset: 5};
  const STATE_LABELS = {free: "Libre", ready: "Prête", occupied: "Occupée", needs_cleaning: "À nettoyer"};

  function svg(name, attributes, parent) {
    const node = document.createElementNS(SVG_NS, name);
    for (const [key, value] of Object.entries(attributes || {})) node.setAttribute(key, value);
    if (parent) parent.appendChild(node);
    return node;
  }

  function tableSize(capacity) {
    if (capacity <= 2) return {width: 74, height: 74};
    const perSide = Math.ceil((capacity <= 4 ? 4 : capacity - 2) / (capacity <= 4 ? 4 : 2));
    return {width: Math.max(86, perSide * 40), height: 70};
  }

  // One entry per seat: centre and orientation, relative to the table centre.
  function chairs(capacity, size) {
    const x = size.width / 2 + CHAIR.offset + CHAIR.depth / 2;
    const y = size.height / 2 + CHAIR.offset + CHAIR.depth / 2;
    if (capacity <= 1) return [[0, y, false]];
    if (capacity === 2) return [[-x, 0, true], [x, 0, true]];
    const seats = capacity === 3 ? [[0, -y, false], [x, 0, true], [-x, 0, true]] : [[-x, 0, true], [x, 0, true]];
    const rest = capacity - seats.length;
    const top = Math.ceil(rest / 2);
    for (const [count, side] of [[top, -y], [rest - top, y]]) {
      if (capacity === 3 && side < 0) continue;
      for (let index = 0; index < count; index += 1) seats.push([size.width * ((index + 0.5) / count - 0.5), side, false]);
    }
    return seats.slice(0, capacity);
  }

  function centroid(points) {
    return [0, 1].map(axis => points.reduce((sum, point) => sum + point[axis], 0) / points.length);
  }

  // Camera positions, spread to fill the room, then pushed apart until nothing overlaps.
  function layout(tables, polygons) {
    const margin = 2 * (CHAIR.offset + CHAIR.depth) + GAP;
    const items = tables.map(table => {
      const size = tableSize(table.capacity);
      const polygon = polygons[table.id];
      return {table, size, w: size.width + margin, h: size.height + margin,
              at: polygon && polygon.length >= 3 ? centroid(polygon) : null};
    });
    if (items.every(item => item.at)) {
      const range = axis => {
        const values = items.map(item => item.at[axis]);
        return [Math.min(...values), Math.max(...values)];
      };
      const [x0, x1] = range(0);
      const [y0, y1] = range(1);
      for (const item of items) {
        item.x = (x1 - x0 > 0.01 ? (item.at[0] - x0) / (x1 - x0) : 0.5) * (ROOM.width - 100);
        item.y = (y1 - y0 > 0.01 ? (item.at[1] - y0) / (y1 - y0) : 0.5) * (ROOM.height - 100);
      }
      for (let round = 0; round < 300; round += 1) {
        let moved = false;
        for (let i = 0; i < items.length; i += 1) for (let j = i + 1; j < items.length; j += 1) {
          const a = items[i];
          const b = items[j];
          const overlapX = (a.w + b.w) / 2 - Math.abs(a.x - b.x);
          const overlapY = (a.h + b.h) / 2 - Math.abs(a.y - b.y);
          if (overlapX <= 0.5 || overlapY <= 0.5) continue;
          moved = true;
          const axis = overlapX < overlapY ? "x" : "y";
          const push = Math.min(overlapX, overlapY) / 2 * (a[axis] <= b[axis] ? 1 : -1);
          a[axis] -= push;
          b[axis] += push;
        }
        if (!moved) break;
      }
    } else {               // no calibrated position (simulation): simple rows
      const columns = Math.ceil(Math.sqrt(items.length * 1.6));
      items.forEach((item, index) => { item.x = (index % columns) * 130; item.y = Math.floor(index / columns) * 124; });
    }
    return items;
  }

  function create(container, onSelect) {
    let layoutKey = "";
    let nodes = new Map();

    function build(tables, polygons) {
      const items = layout(tables, polygons);
      const left = Math.min(...items.map(item => item.x - item.w / 2));
      const right = Math.max(...items.map(item => item.x + item.w / 2));
      const top = Math.min(...items.map(item => item.y - item.h / 2));
      const bottom = Math.max(...items.map(item => item.y + item.h / 2));
      const extra = Math.max(0, 300 - (right - left)) / 2;     // few tables: keep them at a normal size
      container.replaceChildren();
      const root = svg("svg", {viewBox: `${left - extra} ${top} ${right - left + extra * 2} ${bottom - top}`, role: "group", "aria-label": "Plan de la salle"}, container);
      nodes = new Map();
      for (const item of items) {
        const {table, size} = item;
        const group = svg("g", {class: "plan-table", transform: `translate(${item.x.toFixed(1)} ${item.y.toFixed(1)})`, tabindex: 0, role: "button"}, root);
        const seats = chairs(table.capacity, size).map(([x, y, vertical]) => svg("rect", {
          class: "plan-chair",
          x: x - (vertical ? CHAIR.depth : CHAIR.length) / 2, y: y - (vertical ? CHAIR.length : CHAIR.depth) / 2,
          width: vertical ? CHAIR.depth : CHAIR.length, height: vertical ? CHAIR.length : CHAIR.depth, rx: 4,
        }, group));
        svg("rect", {class: "plan-top", x: -size.width / 2, y: -size.height / 2, width: size.width, height: size.height, rx: table.capacity <= 2 ? size.width / 2 : 12}, group);
        const name = svg("text", {class: "plan-name", y: -3}, group);
        name.textContent = table.id;
        const guests = svg("text", {class: "plan-guests", y: 18}, group);
        const mark = svg("g", {class: "plan-alert", transform: `translate(${size.width / 2 - 2} ${2 - size.height / 2})`}, group);
        svg("circle", {r: 11}, mark);
        svg("text", {y: 5}, mark).textContent = "!";
        const choose = () => onSelect(table.id);
        group.addEventListener("click", choose);
        group.addEventListener("keydown", event => {
          if (event.key === "Enter" || event.key === " ") { event.preventDefault(); choose(); }
        });
        nodes.set(table.id, {group, seats, guests, mark});
      }
    }

    function update({tables, polygons, states, alertTables, selected}) {
      const key = JSON.stringify([tables.map(table => [table.id, table.capacity]), polygons]);
      if (key !== layoutKey) {
        layoutKey = key;
        if (tables.length) build(tables, polygons);
        else container.replaceChildren();
      }
      for (const table of tables) {
        const node = nodes.get(table.id);
        const state = states[table.id] || "free";
        const alert = alertTables.has(table.id);
        node.group.setAttribute("class", `plan-table is-${state}${table.id === selected ? " is-selected" : ""}`);
        node.group.setAttribute("aria-pressed", String(table.id === selected));
        node.group.setAttribute("aria-label", `${table.id}, ${STATE_LABELS[state] || state}, ${table.guests} sur ${table.capacity} places${alert ? ", alerte" : ""}`);
        node.seats.forEach((seat, index) => seat.classList.toggle("is-taken", index < table.guests));
        node.guests.textContent = state === "occupied" ? `${table.guests} / ${table.capacity}` : (STATE_LABELS[state] || state);
        node.mark.toggleAttribute("hidden", !alert);
      }
    }

    return {update};
  }

  return {create, STATE_LABELS};
})();
