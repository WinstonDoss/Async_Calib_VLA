// Dependency-free bar and dot-pair charts for the ablation pages.
// Each <div data-chart="bars|pairs"> holds a <script type="application/json"> spec.
(function () {
  "use strict";
  const tip = document.createElement("div");
  tip.className = "chart-tip";
  tip.hidden = true;
  tip.setAttribute("role", "status");
  document.body.appendChild(tip);

  let digits = 2;
  const fmt = (v) => v.toFixed(digits);
  const pct = (v, s) => (100 * (v - s.min)) / (s.max - s.min);

  function place(event, row) {
    const box = row.getBoundingClientRect();
    const x = event && event.clientX ? event.clientX : box.left + box.width / 2;
    const y = event && event.clientY ? event.clientY : box.top;
    const w = tip.offsetWidth;
    tip.style.left = Math.max(8, Math.min(window.innerWidth - w - 8, x + 14)) + "px";
    tip.style.top = Math.max(8, y - tip.offsetHeight - 12) + "px";
  }

  function hover(row, html) {
    const show = (e) => { tip.innerHTML = html; tip.hidden = false; place(e, row); };
    row.addEventListener("pointerenter", show);
    row.addEventListener("pointermove", (e) => place(e, row));
    row.addEventListener("pointerleave", () => { tip.hidden = true; });
    row.addEventListener("focus", show);
    row.addEventListener("blur", () => { tip.hidden = true; });
  }

  function el(tag, cls, parent) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (parent) parent.appendChild(node);
    return node;
  }

  function grid(plot, s) {
    for (const t of s.ticks) el("span", "gridline", plot).style.left = pct(t, s) + "%";
  }

  function axis(root, s) {
    const a = el("div", "axis", root);
    el("span", "", a);
    const ticks = el("div", "ticks", a);
    for (const t of s.ticks) {
      const label = el("span", "", ticks);
      label.textContent = t + (t === s.ticks[s.ticks.length - 1] ? " " + s.unit : "");
      label.style.left = pct(t, s) + "%";
    }
  }

  function label(row, r) {
    const l = el("div", "row-label", row);
    l.textContent = r.label;
    if (r.sub) el("small", "", l).textContent = r.sub;
  }

  function bars(root, s) {
    const rows = el("div", "rows", root);
    for (const r of s.rows) {
      const row = el("div", "row", rows);
      row.tabIndex = 0;
      row.setAttribute("aria-label", `${r.label}: ${fmt(r.value)} ${s.unit}`);
      label(row, r);
      const plot = el("div", "plot", row);
      grid(plot, s);
      const bar = el("div", r.muted ? "bar alt" : "bar", plot);
      bar.style.width = pct(r.value, s) + "%";
      const value = el("span", "bar-value", plot);
      value.textContent = fmt(r.value);
      value.style.left = pct(r.value, s) + "%";
      hover(row, `<b>${r.label}</b><br>${fmt(r.value)} ${s.unit}${r.tip ? "<br>" + r.tip : ""}`);
    }
    axis(root, s);
  }

  function pairs(root, s) {
    const legend = el("div", "legend", root);
    s.series.forEach((name, i) => {
      const item = el("span", "", legend);
      el("i", "key " + "ab"[i], item);
      item.append(name);
    });
    const rows = el("div", "rows", root);
    for (const r of s.rows) {
      const row = el("div", "row", rows);
      row.tabIndex = 0;
      row.setAttribute("aria-label", `${r.label}: ${s.series[0]} ${fmt(r.a)}, ${s.series[1]} ${fmt(r.b)} ${s.unit}`);
      label(row, r);
      const plot = el("div", "plot", row);
      grid(plot, s);
      const lo = Math.min(r.a, r.b), hi = Math.max(r.a, r.b);
      const link = el("div", "link", plot);
      link.style.left = pct(lo, s) + "%";
      link.style.width = pct(hi, s) - pct(lo, s) + "%";
      el("span", "dot a", plot).style.left = pct(r.a, s) + "%";
      el("span", "dot b", plot).style.left = pct(r.b, s) + "%";
      const value = el("span", "bar-value", plot);
      value.textContent = fmt(r.b);
      // Label the second series' dot: outside it on the right, or on its left when it is the lower value.
      if (r.b >= r.a) {
        value.style.left = `calc(${pct(r.b, s)}% + 4px)`;
      } else {
        value.style.left = `calc(${pct(r.b, s)}% - 10px)`;
        value.style.transform = "translateX(-100%)";
      }
      hover(row, `<b>${r.label}</b><br><i style="background:var(--series-a)"></i>${s.series[0]}: ${fmt(r.a)} ${s.unit}` +
        `<br><i style="background:var(--series-b)"></i>${s.series[1]}: ${fmt(r.b)} ${s.unit}` +
        `<br>Difference: ${fmt(r.b - r.a)} ${s.unit}`);
    }
    axis(root, s);
  }

  document.querySelectorAll("[data-chart]").forEach((root) => {
    const spec = JSON.parse(root.querySelector('script[type="application/json"]').textContent);
    digits = spec.digits ?? 2;
    (root.dataset.chart === "pairs" ? pairs : bars)(root, spec);
  });
})();
