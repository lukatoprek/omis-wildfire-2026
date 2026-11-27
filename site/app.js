// The 2026 Omiš wildfire in Sentinel-2, -3 and -5P data.
// Plain JavaScript, no dependencies. All geometry arrives in frame pixels from site/data/*.json;
// the browser never projects anything.
(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const motionQuery = matchMedia("(prefers-reduced-motion: reduce)");
  const reduced = () => motionQuery.matches;
  const EASING = "cubic-bezier(0.2, 0, 0, 1)";
  const ease = cubicBezier(0.2, 0, 0, 1);
  // Changes between observations use one symmetric curve, so every step feels the same speed.
  const FADE_EASING = "cubic-bezier(0.45, 0, 0.55, 1)";
  const fade = cubicBezier(0.45, 0, 0.55, 1);

  const VIEWS = {
    s3: { name: "Sentinel-3", frame: "local" },
    s5p: { name: "Sentinel-5P", frame: "regional" },
    s2: { name: "Sentinel-2", frame: "local" },
  };

  // Data colours (constant, independent of the satellite theme colours). The Sentinel-3 scale comes
  // from s3.json, so the legend always matches the rendered surface.
  const CO_STOPS = ["#EBDDF3", "#C9A6E0", "#9E6BC7", "#6E3FA0", "#3E1C66"]; // 0, 1.5, 3, 4.5, 6+
  const CO_MAX = 6;
  const CO_OPAQUE_AT = 2; // opacity rises from 0 at enh <= 0 to 0.9 at enh >= 2
  // ms. 'tick' is every change between observations (click, key, play); 'enter' is the first data
  // layer fading in on an empty map when a view is opened.
  const DURATION = { view: 400, zoom: 700, drag: 350, tick: 1100, hold: 1600, enter: 1400, trace: 1000, overlay: 600 };

  // ------------------------------------------------------------------ helpers

  function cubicBezier(x1, y1, x2, y2) {
    const cx = 3 * x1, bx = 3 * (x2 - x1) - cx, ax = 1 - cx - bx;
    const cy = 3 * y1, by = 3 * (y2 - y1) - cy, ay = 1 - cy - by;
    const sampleX = (t) => ((ax * t + bx) * t + cx) * t;
    const sampleY = (t) => ((ay * t + by) * t + cy) * t;
    return (x) => {
      if (x <= 0) return 0;
      if (x >= 1) return 1;
      let lo = 0, hi = 1, t = x;
      for (let i = 0; i < 24; i += 1) {
        if (sampleX(t) < x) lo = t; else hi = t;
        t = (lo + hi) / 2;
      }
      return sampleY(t);
    };
  }

  /** Run fn(k) with eased k from 0 to 1 over ms; returns a cancel function. Instant with reduced motion. */
  function tween(ms, fn, done, curve = ease) {
    if (reduced() || ms <= 0) {
      fn(1);
      if (done) done();
      return () => {};
    }
    let start = null, frame = 0, stopped = false;
    const step = (now) => {
      if (stopped) return;
      if (start === null) start = now;
      const k = Math.min(1, (now - start) / ms);
      fn(curve(k));
      if (k < 1) frame = requestAnimationFrame(step);
      else if (done) done();
    };
    frame = requestAnimationFrame(step);
    return () => { stopped = true; cancelAnimationFrame(frame); };
  }

  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const smooth = (x) => { const t = clamp(x, 0, 1); return t * t * (3 - 2 * t); };
  const lerp = (a, b, f) => a + (b - a) * f;
  const fmtInt = (n) => Math.round(n).toLocaleString("en-GB");

  function el(tag, attrs = {}, parent = null, text = null) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (text !== null) node.textContent = text;
    if (parent) parent.appendChild(node);
    return node;
  }

  function svg(tag, attrs = {}, parent = null) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (parent) parent.appendChild(node);
    return node;
  }

  function hexToRgb(hex) {
    const n = parseInt(hex.slice(1), 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }

  function coColor(enh) {
    const x = clamp(enh, 0, CO_MAX) / CO_MAX * (CO_STOPS.length - 1);
    const i = Math.min(Math.floor(x), CO_STOPS.length - 2);
    const a = hexToRgb(CO_STOPS[i]), b = hexToRgb(CO_STOPS[i + 1]);
    const f = x - i;
    return `rgb(${a.map((v, k) => Math.round(lerp(v, b[k], f))).join(",")})`;
  }

  // ------------------------------------------------------------------ scenes

  /** One map scene: an inline SVG in a frame's pixel space, with one data layer per timeline tick. */
  class Scene {
    constructor(key, frame, mapEl) {
      this.key = key;
      this.frame = frame;
      this.frameName = VIEWS[key].frame;
      this.root = el("div", { class: "scene", "data-view": key }, mapEl);
      this.svg = svg("svg", {
        viewBox: `0 0 ${frame.w} ${frame.h}`, preserveAspectRatio: "xMidYMid slice", role: "img",
      }, this.root);
      this.layers = [];
      this.scaled = []; // [element, attribute, value in screen pixels]
    }

    image(href, parent = this.svg) {
      return svg("image", { href, x: 0, y: 0, width: this.frame.w, height: this.frame.h,
        preserveAspectRatio: "none" }, parent);
    }

    /** Keep an attribute at a fixed size in screen pixels whatever the map size. */
    screenPx(node, attr, value) {
      this.scaled.push([node, attr, value]);
    }

    labels(places) {
      for (const p of places) {
        const g = svg("g", { class: "place" }, this.svg);
        svg("circle", { class: "place-dot", r: 2, cx: 0, cy: 0 }, g);
        const t = svg("text", { class: "place-label", x: 8, y: 5, "font-size": 15, "stroke-width": 3 }, g);
        t.textContent = p.name;
        this.scaled.push([g, "transform", (upp) => `translate(${p.x} ${p.y}) scale(${upp})`]);
      }
    }

    resize(width, height) {
      const upp = 1 / Math.max(width / this.frame.w, height / this.frame.h);
      for (const [node, attr, value] of this.scaled) {
        if (typeof value === "function") node.setAttribute(attr, value(upp));
        else if (Array.isArray(value)) node.setAttribute(attr, value.map((v) => v * upp).join(" "));
        else node.setAttribute(attr, value * upp);
      }
    }

    /**
     * Show the mix between observation a and observation b at fraction f (0 = a, 1 = b).
     * Data overlays (stagger) fade the old layer out before the new one fades in, so two
     * observations are never shown on top of each other. Full images crossfade: the lower one
     * stays opaque while the upper one fades, so the map never shows through.
     */
    setMix(a, b, f) {
      this.layers.forEach((layer, i) => {
        let opacity = 0;
        if (a === b) opacity = i === a ? 1 : 0;
        else if (this.stagger) opacity = i === a ? 1 - smooth(f / 0.6) : i === b ? smooth((f - 0.4) / 0.6) : 0;
        else if (i === a || i === b) {
          const upper = Math.max(a, b);
          opacity = i !== upper ? 1 : i === b ? f : 1 - f;
        }
        layer.style.opacity = String(opacity);
      });
    }

    settle() {}
    unsettle() {}
    enter() {}
    reset() {}
  }

  /** Fade a group in from nothing, after a delay (the map stays empty until then). */
  function fadeIn(node, delay) {
    node.getAnimations().forEach((a) => a.cancel());
    if (reduced()) return;
    node.animate([{ opacity: 0 }, { opacity: 1 }],
      { duration: DURATION.enter, delay, easing: FADE_EASING, fill: "backwards" });
  }

  /** Draw a path in by animating its dash offset (pathLength is 1), optionally after a delay. */
  function tracePath(path, ms, delay = 0) {
    path.getAnimations().forEach((a) => a.cancel());
    if (reduced()) return;
    path.animate([{ strokeDashoffset: "1.001" }, { strokeDashoffset: "0" }],
      { duration: ms, delay, easing: FADE_EASING, fill: "backwards" });
  }

  function perimeterPath(d, parent, scene) {
    const p = svg("path", { class: "perimeter", d, pathLength: 1, "stroke-dasharray": "1 2" }, parent);
    scene.screenPx(p, "stroke-width", 2);
    return p;
  }

  function buildS3(data, mapEl) {
    const scene = new Scene("s3", data.frames.local, mapEl);
    const { passes } = data.s3;
    scene.image(`data/${data.s3.base_image}`);
    scene.stagger = true;
    const layers = svg("g", { class: "data-layers" }, scene.svg);
    for (const pass of passes) {
      const g = svg("g", { class: "tick-layer" }, layers);
      if (pass.image) scene.image(`data/${pass.image}`, g);
      scene.layers.push(g);
    }
    const perimeter = perimeterPath(data.s3.perimeter_path, scene.svg, scene);
    scene.labels(data.labels.local);
    // Opening the view starts from an empty map: once the scene's own transition has finished, the
    // first pass fades in while the perimeter traces itself.
    scene.enter = (delayMs) => {
      fadeIn(layers, delayMs);
      tracePath(perimeter, DURATION.trace, delayMs);
    };
    scene.describe = (i) => {
      const p = passes[i], t = data.timeline.s3.ticks[i];
      if (!p.pixels.length) return `Sentinel-3 view of Omiš, ${t.full_label}, no fire detected, clear sky`;
      const corrected = p.coregistered
        ? `, positions corrected by ${p.coregistered.distance_km} km to match ${p.coregistered.reference}` : "";
      return `Sentinel-3 fire radiative power over Omiš, ${t.full_label}, ${p.n_px.in} fire pixels, `
        + `total ${fmtInt(p.frp_total_mw)} MW${corrected}`;
    };
    return scene;
  }

  function buildS5P(data, mapEl) {
    const scene = new Scene("s5p", data.frames.regional, mapEl);
    scene.image(`data/${data.s5p.background_image}`);
    scene.stagger = true;
    const layers = svg("g", { class: "data-layers" }, scene.svg);
    scene.enter = (delayMs) => fadeIn(layers, delayMs);
    for (const day of data.s5p.days) {
      const g = svg("g", { class: "tick-layer" }, layers);
      for (const px of day.pixels) {
        const alpha = 0.9 * clamp(px.enh / CO_OPAQUE_AT, 0, 1);
        if (alpha <= 0) continue;
        svg("polygon", { points: px.points.map((pt) => pt.join(",")).join(" "), fill: coColor(px.enh),
          "fill-opacity": alpha.toFixed(3) }, g);
      }
      scene.layers.push(g);
    }
    const r = data.frames.local_in_regional;
    const outline = svg("rect", { class: "frame-outline", x: r.x, y: r.y, width: r.w, height: r.h }, scene.svg);
    scene.screenPx(outline, "stroke-width", 1.5);
    scene.screenPx(outline, "stroke-dasharray", [4, 3]);
    scene.labels(data.labels.regional);
    scene.describe = (i) => {
      const d = data.s5p.days[i], t = data.timeline.s5p.ticks[i];
      const before = d.role === "before" ? ", before the fire started" : "";
      const sign = d.local_enhancement >= 0 ? "" : "minus ";
      return `Sentinel-5P carbon monoxide above the regional level, ${t.full_label}${before}, `
        + `median near the fire ${sign}${Math.abs(d.local_enhancement).toFixed(2)} times 10 to the 18 molecules per square centimetre above the regional level`;
    };
    return scene;
  }

  function buildS2(data, mapEl, state) {
    const scene = new Scene("s2", data.frames.local, mapEl);
    const { dates } = data.s2;
    for (const d of dates) {
      const g = svg("g", { class: "tick-layer" }, scene.svg);
      scene.image(`data/${d.image}`, g);
      scene.layers.push(g);
    }
    const overlay = svg("g", { class: "s2-overlay" }, scene.svg);
    scene.image(`data/${data.s2.severity_image}`, overlay).setAttribute("style", "image-rendering: pixelated");
    const perimeter = perimeterPath(data.s2.perimeter_path, overlay, scene);
    scene.labels(data.labels.local);
    const last = dates.length - 1;
    let settledAt = 0;

    scene.updateOverlay = (switching = false) => {
      const on = settledAt === last && state.severityOn;
      const wasOn = overlay.classList.contains("is-on");
      overlay.classList.toggle("is-switching", switching);
      overlay.classList.toggle("is-on", on);
      if (on && !wasOn) tracePath(perimeter, switching ? 300 : DURATION.overlay);
    };
    scene.settle = (i) => { settledAt = i; scene.updateOverlay(); };
    scene.unsettle = () => { settledAt = -1; scene.updateOverlay(); };
    scene.reset = () => { settledAt = 0; overlay.classList.remove("is-on"); };
    scene.describe = (i) => {
      const t = data.timeline.s2.ticks[i];
      const withOverlay = i === last && state.severityOn
        ? `, with burn severity and the burn perimeter, ${fmtInt(roundTo(data.s2.area_ha.total, 10))} ha` : "";
      return `Sentinel-2 true colour image of the Omiš area, ${t.full_label}${withOverlay}`;
    };
    return scene;
  }

  const roundTo = (v, step) => Math.round(v / step) * step;

  // ------------------------------------------------------------------ legend

  function lineSample(parent, kind) {
    const s = svg("svg", { viewBox: "0 0 26 14", "aria-hidden": "true" }, parent);
    svg("rect", { x: 0, y: 0, width: 26, height: 14, rx: 2, fill: "#44575C" }, s);
    if (kind === "line") svg("line", { x1: 4, y1: 7, x2: 22, y2: 7, stroke: "#FFFFFF", "stroke-width": 2 }, s);
    else svg("rect", { x: 7.75, y: 2.75, width: 10.5, height: 8.5, fill: "none", stroke: "#FFFFFF", "stroke-width": 1.5, "stroke-dasharray": "4 3" }, s);
    return s;
  }

  function swatches(parent, items, grid = false) {
    const row = el("div", { class: `lg-swatches${grid ? " is-grid" : ""}` }, parent);
    for (const item of items) {
      const sw = el("div", { class: "lg-swatch" }, row);
      el("i", { style: `background:${item.color}` }, sw);
      el("span", {}, sw, item.label);
    }
    return row;
  }

  /** Continuous colour bar on a log scale, labelled at the given values; the last label gets a "+". */
  function logBar(parent, stops, labels) {
    const lo = Math.log10(stops[0].value), hi = Math.log10(stops[stops.length - 1].value);
    const at = (v) => ((Math.log10(v) - lo) / (hi - lo)) * 100;
    const scale = el("div", { class: "lg-scale" }, parent);
    const gradient = stops.map((st) => `${st.color} ${at(st.value).toFixed(1)}%`).join(", ");
    el("div", { class: "lg-bar", style: `background: linear-gradient(to right, ${gradient})` }, scale);
    const ticks = el("div", { class: "lg-ticks" }, scale);
    labels.forEach((v, i) => el("span", { style: `left:${at(v)}%` }, ticks,
      `${fmtInt(v)}${i === labels.length - 1 ? "+" : ""}`));
    return scale;
  }

  function meta(parent, lines) {
    const ul = el("ul", { class: "lg-meta" }, parent);
    for (const line of lines) el("li", {}, ul, line);
  }

  function sample(parent, kind, text) {
    const row = el("div", { class: "lg-sample" }, parent);
    lineSample(row, kind);
    el("span", {}, row, text);
  }

  function renderLegend(root, view, i, data, state, onSwitch) {
    root.replaceChildren();
    root.classList.remove("is-off");
    const tl = data.timeline[view].ticks[i];
    const s2Date = (role) => data.timeline.s2.ticks[data.s2.dates.findIndex((d) => d.role === role)].date_label;
    if (view === "s3") {
      const p = data.s3.passes[i];
      const surface = data.s3.surface;
      el("p", { class: "lg-title" }, el("div", { class: "lg-head" }, root), "Fire radiative power, MW per km²");
      logBar(root, surface.stops, surface.legend_ticks);
      sample(root, "line", `Final burn perimeter, ${s2Date("post")}`);
      if (!p.pixels.length) el("p", { class: "lg-note" }, root, "No fire detected, clear sky");
      const lines = [tl.legend_time, `${p.sat} SLSTR, 1 km pixels, edges softened by ${surface.soften_m} m`];
      if (p.coregistered) {
        lines.push(`Positions corrected by ${p.coregistered.distance_km} km to match ${p.coregistered.reference} (see Sources)`);
      }
      lines.push(`Image: Sentinel-2, ${s2Date("pre")}`);
      meta(root, lines);
    } else if (view === "s5p") {
      const d = data.s5p.days[i];
      el("p", { class: "lg-title" }, el("div", { class: "lg-head" }, root), "Carbon monoxide above the regional level");
      const scale = el("div", { class: "lg-scale" }, root);
      el("div", { class: "lg-bar", style: `background: linear-gradient(to right, ${CO_STOPS.join(", ")})` }, scale);
      const ticks = el("div", { class: "lg-ticks" }, scale);
      [["0", 0], ["2", 2], ["4", 4], ["6+", 6]].forEach(([label, v]) => el("span", { style: `left:${(v / CO_MAX) * 100}%` }, ticks, label));
      el("div", { class: "lg-unit" }, scale, "10¹⁸ molecules/cm²");
      sample(root, "frame", "Local map frame");
      if (d.role === "before") el("p", { class: "lg-note" }, root, "Before the fire started");
      meta(root, [tl.legend_time, "Sentinel-5P TROPOMI, about 5.5 × 7 km pixels", `Image: Sentinel-2, ${s2Date("morning_after")}`]);
    } else {
      const d = data.s2.dates[i];
      const last = i === data.s2.dates.length - 1;
      const head = el("div", { class: "lg-head" }, root);
      if (!last) {
        el("p", { class: "lg-title" }, head, "Sentinel-2 true colour");
        meta(root, [tl.legend_time, `${d.platform} MSI, 10 m`]);
        return;
      }
      el("label", { class: "lg-title", for: "severity-switch" }, head, "Burn severity");
      const sw = el("span", { class: "switch" }, head);
      const input = el("input", { type: "checkbox", role: "switch", id: "severity-switch" }, sw);
      input.checked = state.severityOn;
      el("span", { class: "switch-track", "aria-hidden": "true" }, sw);
      sw.addEventListener("click", (e) => { if (e.target !== input) input.click(); });
      const classes = data.s2.classes.map((c) => ({ color: c.color, label: c.label }));
      swatches(root, classes, true);
      root.classList.toggle("is-off", !state.severityOn);
      sample(root, "line", `Burn perimeter, ${fmtInt(roundTo(data.s2.area_ha.total, 10))} ha`);
      input.addEventListener("change", () => {
        state.severityOn = input.checked;
        root.classList.toggle("is-off", !input.checked);
        onSwitch();
      });
      const pre = data.s2.dates.find((x) => x.role === "pre");
      meta(root, [tl.legend_time, `${d.platform} MSI, 10 m; severity at 20 m, compared with ${s2Date(pre.role)}`]);
    }
  }

  // ------------------------------------------------------------------ timeline

  /** A track of observation ticks with a draggable handle, click-to-jump, keyboard and playback. */
  class Timeline {
    constructor(root, callbacks) {
      this.root = root;
      this.cb = callbacks;
      this.track = root.querySelector(".track");
      this.items = root.querySelector(".track-items");
      this.handle = root.querySelector(".handle");
      this.button = root.querySelector(".play");
      this.mix = { a: 0, b: 0, f: 0 };
      this.nearest = -1;
      this.cancelAnim = () => {};
      this.holdTimer = 0;
      this.playing = false;
      this.dragging = false;
      this.measure = document.createElement("canvas").getContext("2d");
      this.bind();
    }

    load(spec) {
      this.stop();
      this.cancelAnim();
      this.cancelAnim = () => {};
      this.dragging = false;
      this.handle.classList.remove("is-dragging");
      this.mix = { a: 0, b: 0, f: 0 };   // never carry a tick index over from the previous view
      this.spec = spec;
      this.start = Date.parse(spec.axis.start_utc);
      this.end = Date.parse(spec.axis.end_utc);
      this.times = spec.ticks.map((t) => Date.parse(t.time_utc));
      this.handle.setAttribute("aria-valuemin", "1");
      this.handle.setAttribute("aria-valuemax", String(spec.ticks.length));
      this.nearest = -1;
      this.layout();
      this.setMix(0, 0, 0);
      this.settled(0, false);
    }

    xAt(time) {
      return ((time - this.start) / (this.end - this.start)) * this.width;
    }

    textWidth(text, size, weight) {
      this.measure.font = `${weight} ${size}px Overpass, sans-serif`;
      return Math.ceil(this.measure.measureText(text).width);
    }

    /** Positions every tick, mark and label; labels that would collide move to rows below the track. */
    layout() {
      if (!this.spec) return;
      this.width = this.track.clientWidth;
      this.xs = this.times.map((t) => this.xAt(t));
      this.items.replaceChildren();
      const phone = matchMedia("(max-width: 719.98px)").matches;
      const tickSize = phone ? 12 : 13;
      const ROW_Y = { above: 0, b1: 36, b2: 54, b3: 72 };
      const used = { above: [], b1: [], b2: [], b3: [] };
      const GAP = 8;
      const place = (cx, w, rows) => {
        for (const row of rows) {
          const left = clamp(cx - w / 2, 0, Math.max(0, this.width - w));
          if (used[row].every(([l, r]) => left + w + GAP <= l || left >= r + GAP)) {
            used[row].push([left, left + w]);
            return { row, left };
          }
        }
        const row = rows[rows.length - 1];
        const left = clamp(cx - w / 2, 0, Math.max(0, this.width - w));
        used[row].push([left, left + w]);
        return { row, left };
      };

      this.tickLabels = this.spec.ticks.map((t, i) => {
        const x = this.xs[i];
        el("div", { class: "tl-tick", style: `left:${x}px` }, this.items);
        const w = this.textWidth(t.label, tickSize, 700);
        const { row, left } = place(x, w, ["above", "b1"]);
        return el("div", { class: "tl-label", style: `left:${left}px;top:${ROW_Y[row]}px;width:${w}px;text-align:center` }, this.items, t.label);
      });

      let bottom = 44;
      for (const m of this.spec.marks) {
        const x = this.xAt(Date.parse(m.time_utc));
        const w = this.textWidth(m.label, 12, 400);
        const { row, left } = place(x, w, ["b1", "b2", "b3"]);
        const y = ROW_Y[row];
        el("div", { class: `tl-mark ${m.kind === "event" ? "is-event" : "is-day"}`,
          style: `left:${x}px;top:${m.kind === "event" ? 12 : 18}px;height:${y - (m.kind === "event" ? 12 : 18) + 2}px` }, this.items);
        el("div", { class: "tl-label tl-mark-label", style: `left:${left}px;top:${y}px` }, this.items, m.label);
        bottom = Math.max(bottom, y + 18);
      }
      for (const label of this.tickLabels) bottom = Math.max(bottom, parseFloat(label.style.top) + 18);
      this.track.style.setProperty("--track-h", `${bottom + 4}px`);
      this.positionHandle();
      this.markNearest(true);
    }

    positionHandle() {
      const { a, b, f } = this.mix;
      if (!this.xs) return;
      this.handle.style.left = `${lerp(this.xs[a], this.xs[b], f)}px`;
    }

    setMix(a, b, f) {
      this.mix = { a, b, f };
      this.positionHandle();
      this.cb.onMix(a, b, f);
      if (f > 0 && f < 1) this.cb.onUnsettle();
      this.markNearest(false);
    }

    markNearest(force) {
      const { a, b, f } = this.mix;
      const near = f < 0.5 ? a : b;
      if (near === this.nearest && !force) return;
      this.nearest = near;
      (this.tickLabels || []).forEach((l, i) => l.classList.toggle("is-near", i === near));
      const tick = this.spec.ticks[near];
      this.handle.setAttribute("aria-valuenow", String(near + 1));
      this.handle.setAttribute("aria-valuetext", tick.full_label);
      this.cb.onNearest(near);
    }

    settled(i, announce = true) {
      this.mix = { a: i, b: i, f: 0 };
      this.positionHandle();
      this.markNearest(false);
      this.cb.onSettle(i, announce);
      if (!this.playing) this.setButton(i === this.spec.ticks.length - 1 ? "replay" : "play");
    }

    /** Crossfade from the current tick straight to the target tick. */
    jumpTo(target, ms, done) {
      this.cancelAnim();
      const { a, b, f } = this.mix;
      const from = f < 0.5 ? a : b;
      if (from === target) {
        this.setMix(target, target, 0);
        this.settled(target);
        if (done) done();
        return;
      }
      this.cancelAnim = tween(ms, (k) => this.setMix(from, target, k), () => {
        this.settled(target);
        if (done) done();
      }, fade);
    }

    /** After a drag, glide to the nearest tick. */
    settleNearest() {
      const { a, b, f } = this.mix;
      const target = f < 0.5 ? 0 : 1;
      this.cancelAnim = tween(DURATION.drag, (k) => this.setMix(a, b, lerp(f, target, k)),
        () => this.settled(target === 0 ? a : b), fade);
    }

    fromX(x) {
      const xs = this.xs, n = xs.length;
      if (n === 1) return this.setMix(0, 0, 0);
      const cx = clamp(x, xs[0], xs[n - 1]);
      let i = 0;
      while (i < n - 2 && cx > xs[i + 1]) i += 1;
      this.setMix(i, i + 1, (cx - xs[i]) / (xs[i + 1] - xs[i] || 1));
    }

    nearestTo(x) {
      let best = 0;
      this.xs.forEach((v, i) => { if (Math.abs(v - x) < Math.abs(this.xs[best] - x)) best = i; });
      return best;
    }

    setButton(mode) {
      this.button.dataset.mode = mode;
      this.button.setAttribute("aria-label", mode === "pause" ? "Pause" : mode === "replay" ? "Replay" : "Play");
    }

    play() {
      const last = this.spec.ticks.length - 1;
      this.playing = true;
      this.setButton("pause");
      const step = () => {
        if (!this.playing) return;
        const current = this.nearest;
        if (current >= last) { this.stop(); return; }
        this.jumpTo(current + 1, DURATION.tick, () => {
          if (!this.playing) return;
          if (this.nearest >= last) this.stop();
          else this.holdTimer = setTimeout(step, DURATION.hold + (reduced() ? DURATION.tick : 0));
        });
      };
      if (this.nearest >= last) {
        this.jumpTo(0, DURATION.tick, () => {
          if (this.playing) this.holdTimer = setTimeout(step, DURATION.hold);
        });
      } else {
        step();
      }
    }

    stop() {
      this.playing = false;
      clearTimeout(this.holdTimer);
      if (this.spec) this.setButton(this.nearest === this.spec.ticks.length - 1 ? "replay" : "play");
    }

    /** Any direct interaction pauses playback and takes over from a running animation. */
    interrupt() {
      if (this.playing) this.stop();
      this.cancelAnim();
    }

    bind() {
      this.button.addEventListener("click", () => {
        if (this.playing) { this.stop(); return; }
        this.play();
      });

      this.handle.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        e.stopPropagation();
        this.interrupt();
        this.dragging = true;
        this.handle.classList.add("is-dragging");
        this.handle.setPointerCapture(e.pointerId);
        this.handle.focus({ preventScroll: true });
      });
      this.handle.addEventListener("pointermove", (e) => {
        if (!this.dragging) return;
        this.fromX(e.clientX - this.track.getBoundingClientRect().left);
      });
      const release = () => {
        if (!this.dragging) return;
        this.dragging = false;
        this.handle.classList.remove("is-dragging");
        this.settleNearest();
      };
      this.handle.addEventListener("pointerup", release);
      this.handle.addEventListener("pointercancel", release);

      this.track.addEventListener("pointerdown", (e) => {
        if (e.target === this.handle || e.button !== 0) return;
        this.interrupt();
        this.jumpTo(this.nearestTo(e.clientX - this.track.getBoundingClientRect().left), DURATION.tick);
      });

      this.handle.addEventListener("keydown", (e) => {
        const last = this.spec.ticks.length - 1;
        const current = this.nearest;
        let target = null;
        if (e.key === "ArrowRight" || e.key === "ArrowUp") target = Math.min(last, current + 1);
        else if (e.key === "ArrowLeft" || e.key === "ArrowDown") target = Math.max(0, current - 1);
        else if (e.key === "Home") target = 0;
        else if (e.key === "End") target = last;
        if (target === null) return;
        e.preventDefault();
        this.interrupt();
        this.jumpTo(target, DURATION.tick);
      });
    }
  }

  // ------------------------------------------------------------------ view switching

  let switchToken = 0;

  /** Show `to` instead of `from`. A newer switch always takes over cleanly from one still running. */
  function switchScenes(from, to, all, data, done) {
    const token = ++switchToken;
    for (const sc of all) {
      sc.root.getAnimations().forEach((a) => a.cancel());
      sc.root.classList.remove("is-leaving");
      sc.root.style.zIndex = "";
      sc.root.classList.toggle("is-active", sc === to);
    }
    const zoom = from.frameName !== to.frameName;
    const finish = () => {
      if (token !== switchToken) return;
      from.root.classList.remove("is-leaving");
      from.root.getAnimations().forEach((a) => a.cancel());
      to.root.getAnimations().forEach((a) => a.cancel());
      from.root.style.zIndex = to.root.style.zIndex = "";
      done();
    };
    if (reduced() || from === to) { finish(); return; }
    from.root.classList.add("is-leaving");
    const timing = { duration: zoom ? DURATION.zoom : DURATION.view, easing: EASING, fill: "both" };
    if (!zoom) {
      to.root.style.zIndex = "2";
      to.root.animate([{ opacity: 0 }, { opacity: 1 }], timing).finished.then(finish, () => {});
      return;
    }
    // The regional frame is k times the local frame and both are centred on the fire, so scaling
    // the regional scene by k (or the local scene by 1/k) about the centre keeps them registered.
    const k = data.frames.regional.w / data.frames.local_in_regional.w;
    const local = from.frameName === "local" ? from : to;
    const regional = local === from ? to : from;
    local.root.style.zIndex = "2";
    if (to === regional) {
      regional.root.animate([{ transform: `scale(${k})` }, { transform: "scale(1)" }], timing);
      local.root.animate([{ transform: "scale(1)", opacity: 1 }, { transform: `scale(${1 / k})`, opacity: 0 }], timing)
        .finished.then(finish, () => {});
    } else {
      regional.root.animate([{ transform: "scale(1)" }, { transform: `scale(${k})` }], timing);
      local.root.animate([{ transform: `scale(${1 / k})`, opacity: 0 }, { transform: "scale(1)", opacity: 1 }], timing)
        .finished.then(finish, () => {});
    }
  }

  // ------------------------------------------------------------------ scroll build

  function scrollBuild() {
    const blocks = [...document.querySelectorAll(".block")];
    const column = document.getElementById("column");
    const line = column.querySelector(".orbit-line");
    const watermark = document.getElementById("watermark");
    for (const shape of document.querySelectorAll(".card-art path, .card-art rect, .card-art ellipse")) {
      shape.setAttribute("pathLength", "1");
    }
    let queued = false;

    const update = () => {
      queued = false;
      const vh = window.innerHeight;
      const lineTop = line.getBoundingClientRect().top;
      const wm = watermark.getBoundingClientRect();
      const full = Math.max(0, wm.top + wm.height / 2 - lineTop);
      line.style.setProperty("--line-len", `${full}px`);
      if (reduced()) {
        blocks.forEach((b) => b.style.removeProperty("--p"));
        line.style.setProperty("--line-p", "1");
        return;
      }
      let reach = 0;
      // How far the page can still scroll. A block near the end may never reach the 55 % line, so its
      // build ends where its top will sit once the page is scrolled to the bottom.
      const remaining = Math.max(0, document.documentElement.scrollHeight - vh - window.scrollY);
      for (const b of blocks) {
        const r = b.getBoundingClientRect();
        const end = Math.max(0.55 * vh, r.top - remaining);
        const start = Math.max(0.92 * vh, end + 0.25 * vh);
        const p = clamp((start - r.top) / (start - end), 0, 1);
        b.style.setProperty("--p", p.toFixed(4));
        if (p > 0) {
          const q = clamp((p - 0.15) / 0.45, 0, 1);
          reach = Math.max(reach, r.top - lineTop + 10 + (r.height - 10) * q);
        }
      }
      line.style.setProperty("--line-p", full ? clamp(reach / full, 0, 1).toFixed(4) : "0");
    };
    const request = () => {
      if (!queued) { queued = true; requestAnimationFrame(update); }
    };
    addEventListener("scroll", request, { passive: true });
    addEventListener("resize", request);
    motionQuery.addEventListener("change", request);
    if (document.fonts) document.fonts.ready.then(request);
    update();
  }

  // ------------------------------------------------------------------ sources

  function renderProducts(list, provenance) {
    const fmt = (iso) => {
      const d = new Date(iso);
      const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
      const hm = `${String(d.getUTCHours()).padStart(2, "0")}:${String(d.getUTCMinutes()).padStart(2, "0")}`;
      return `${d.getUTCDate()} ${months[d.getUTCMonth()]} ${d.getUTCFullYear()}, ${hm} UTC`;
    };
    const notes = [];
    for (const p of provenance) {
      const li = el("li", {}, list);
      const pid = el("span", { class: "pid" }, li, p.product_id);
      if (p.note) {
        notes.push(p.note);
        el("span", { class: "mark", "aria-label": `note ${notes.length}` }, pid, "*".repeat(notes.length));
      }
      el("span", { class: "use" }, li, `${p.mission}, sensed ${fmt(p.sensing_start)}. ${capitalise(p.used_for)}.`);
    }
    notes.forEach((note, i) => {
      const li = el("li", { class: "footnote" }, list, `${"*".repeat(i + 1)} ${note} `);
      el("a", { href: README_CORRECTION }, li, "Details in the README");
      li.append(".");
    });
  }

  const capitalise = (s) => s.charAt(0).toUpperCase() + s.slice(1);
  const README_CORRECTION = "https://github.com/lukatoprek/omis-wildfire-2026#sentinel-3a-position-correction";

  // ------------------------------------------------------------------ main

  async function loadData() {
    const names = ["frames", "s3", "s5p", "s2", "timeline", "labels", "provenance"];
    const entries = await Promise.all(names.map(async (n) => {
      const response = await fetch(`data/${n}.json`);
      if (!response.ok) throw new Error(`data/${n}.json: ${response.status}`);
      return [n, await response.json()];
    }));
    return Object.fromEntries(entries);
  }

  async function main() {
    const data = await loadData();
    const mapEl = document.getElementById("map");
    const legendEl = document.getElementById("legend");
    const live = document.getElementById("live");
    const state = { view: "s3", severityOn: true };

    const scenes = {
      s3: buildS3(data, mapEl),
      s5p: buildS5P(data, mapEl),
      s2: buildS2(data, mapEl, state),
    };
    const scene = () => scenes[state.view];

    const timeline = new Timeline(document.getElementById("timeline"), {
      onMix: (a, b, f) => scene().setMix(a, b, f),
      onUnsettle: () => scene().unsettle(),
      onNearest: (i) => renderLegend(legendEl, state.view, i, data, state, () => {
        scenes.s2.updateOverlay(true);
        scene().svg.setAttribute("aria-label", scene().describe(timeline.nearest));
      }),
      onSettle: (i, announce) => {
        scene().settle(i);
        scene().svg.setAttribute("aria-label", scene().describe(i));
        if (announce) live.textContent = `${VIEWS[state.view].name}, ${data.timeline[state.view].ticks[i].full_label}`;
      },
    });

    const resize = () => {
      const { width, height } = mapEl.getBoundingClientRect();
      Object.values(scenes).forEach((s) => s.resize(width, height));
      timeline.layout();
    };
    new ResizeObserver(resize).observe(mapEl);
    new ResizeObserver(() => timeline.layout()).observe(timeline.track);

    const select = (view, animate) => {
      if (view === state.view && animate) return;
      const from = scene();
      state.view = view;
      document.body.dataset.sat = view;
      const to = scene();
      to.reset();
      timeline.load(data.timeline[view]);
      if (from === to) return;
      to.enter(from.frameName === to.frameName ? DURATION.view : DURATION.zoom);
      switchScenes(from, to, Object.values(scenes), data, () => {
        live.textContent = `${VIEWS[view].name} view, ${data.timeline[view].ticks[0].full_label}`;
      });
    };

    for (const input of document.querySelectorAll('input[name="satellite"]')) {
      input.addEventListener("change", () => { if (input.checked) select(input.value, true); });
    }
    for (const button of document.querySelectorAll(".show-on-map")) {
      button.addEventListener("click", () => {
        const input = document.querySelector(`input[name="satellite"][value="${button.dataset.sat}"]`);
        if (!input.checked) {
          input.checked = true;
          select(input.value, true);
        }
        document.querySelector(".viewer").scrollIntoView({ behavior: reduced() ? "auto" : "smooth", block: "start" });
        input.focus({ preventScroll: true });
      });
    }

    document.body.dataset.sat = state.view;
    scenes.s3.root.classList.add("is-active");
    timeline.load(data.timeline.s3);
    resize();
    scenes.s3.enter(300);
    if (document.fonts) document.fonts.ready.then(() => timeline.layout());
    renderProducts(document.getElementById("products"), data.provenance);
    scrollBuild();
  }

  main().catch((err) => {
    const map = document.getElementById("map");
    map.textContent = "";
    el("p", { style: "padding:24px;margin:0" }, map, `The map data could not be loaded (${err.message}).`);
  });
})();
