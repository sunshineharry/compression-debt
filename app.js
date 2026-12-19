// Verified values directly from data/results/table_s4_displacement.tsv
const ROBUSTNESS_SPECS = [
  {
    label: "Baseline (same field & statement third)",
    primary: { val: 4.15, lo: 2.75, hi: 5.83 },
    full: { val: 4.43, lo: 3.55, hi: 5.93 },
  },
  {
    label: "Alternative unfolding",
    primary: { val: 4.04, lo: 2.69, hi: 5.36 },
    full: { val: 4.14, lo: 3.10, hi: 5.31 },
  },
  {
    label: "Recent versions of Lean only",
    primary: { val: 6.62, lo: 2.19, hi: 7.35 },
    full: { val: 4.73, lo: 3.84, hi: 7.06 },
  },
  {
    label: "Written length over whole project",
    primary: { val: 2.31, lo: 1.17, hi: 3.70 },
    full: { val: 2.23, lo: 1.33, hi: 3.36 },
  },
  {
    label: "AI theorems resampled by paper",
    primary: { val: 4.15, lo: 2.60, hi: 5.71 },
    full: { val: 4.43, lo: 3.54, hi: 5.95 },
  },
  {
    label: "Statements ≤ 5 tokens removed",
    primary: { val: 3.02, lo: 2.18, hi: 4.85 },
    full: { val: 3.89, lo: 3.03, hi: 5.08 },
  },
  {
    label: "Statements incl. development defs",
    primary: { val: 2.92, lo: 1.56, hi: 3.86 },
    full: { val: 3.33, lo: 2.48, hi: 4.74 },
  },
  {
    label: "Binned by unfolded statement length",
    primary: { val: 4.77, lo: 3.38, hi: 6.21 },
    full: { val: 5.10, lo: 3.97, hi: 6.79 },
  },
];

// Presets from table_1_mean_value_theorem.tsv, table_s3_samples.tsv, results.json
const PRESETS = {
  mvt: {
    name: "Mean Value Theorem (Mathlib)",
    sw: 24,
    su: 63123,
    pw: 265,
    pu: 249127,
    note: "Exact worked example from Table 1 & Fig. 1: short written proof (265 tokens) delegates to Cauchy's mean value theorem, yielding low compression debt (δ = -4.44).",
  },
  hadamard: {
    name: "Circulant Hadamard Conjecture (AI)",
    sw: 23,
    su: 60000,
    pw: 61087,
    pu: 826218,
    note: "From paper text: statement of 23 tokens (nearly identical to the mean value theorem) but 61,087 written proof tokens (~231× longer), producing δ = +5.28.",
  },
  mathlib_med: {
    name: "Typical Mathlib Theorem",
    sw: 25,
    su: 12000,
    pw: 45,
    pu: 9295,
    note: "Representative lengths matching Mathlib's median |S|w = 25, |P|w = 45, and median compression debt δ = -4.74 (Table S3).",
  },
  human_med: {
    name: "Typical Human Main Theorem",
    sw: 30,
    su: 50000,
    pw: 8748,
    pu: 133514,
    note: "Representative lengths matching the primary human sample's median |S|w = 30, |P|w = 8,748, and median compression debt δ = +2.95 (Table S3).",
  },
  ai_med: {
    name: "Typical AI Main Theorem",
    sw: 31,
    su: 80000,
    pw: 144708,
    pu: 928160,
    note: "Representative lengths matching the 192 AI main theorems' median |S|w = 31, |P|w = 144,708, and median compression debt δ = +6.59 (Table S3) — higher than every theorem in Mathlib.",
  },
};

function renderForestPlot(mode) {
  const svg = document.getElementById("forest-svg");
  if (!svg) return;

  const W = 890;
  const rowH = mode === "both" ? 46 : 38;
  const topPad = 26;
  const botPad = 56;
  const H = topPad + ROBUSTNESS_SPECS.length * rowH + botPad;
  const leftX = 285;
  const rightX = 710;
  const minVal = -0.5;
  const maxVal = 8.0;

  const xScale = (v) => leftX + ((v - minVal) / (maxVal - minVal)) * (rightX - leftX);
  const zeroX = xScale(0);

  let html = "";
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

  // Vertical gridlines
  for (let tick = 0; tick <= 8; tick += 2) {
    const x = xScale(tick);
    const isZero = tick === 0;
    html += `<line x1="${x}" y1="${topPad - 6}" x2="${x}" y2="${H - botPad + 4}" stroke="${isZero ? "#64748b" : "#e2e8f0"}" stroke-width="${isZero ? 1.5 : 1}" ${isZero ? 'stroke-dasharray="4 4"' : ""} />`;
    html += `<text x="${x}" y="${H - botPad + 22}" text-anchor="middle" font-size="12" fill="#475569">${tick === 0 ? "0" : "+" + tick}</text>`;
  }

  html += `<text x="${(leftX + rightX) / 2}" y="${H - 8}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0b2e59">Compression debt displacement Δδ (AI authors − human authors), 95% CI</text>`;

  // Legend when both
  if (mode === "both") {
    html += `<circle cx="${leftX + 8}" cy="10" r="4.5" fill="#d95f02"/><text x="${leftX + 18}" y="14" font-size="12" fill="#334155">Primary sample (51 projects)</text>`;
    html += `<circle cx="${leftX + 210}" cy="10" r="4.5" fill="#1f3a93"/><text x="${leftX + 220}" y="14" font-size="12" fill="#334155">Full sample (110 projects)</text>`;
  }

  ROBUSTNESS_SPECS.forEach((spec, idx) => {
    const yMid = topPad + idx * rowH + rowH / 2 + (mode === "both" ? 6 : 0);
    if (idx % 2 === 0) {
      html += `<rect x="0" y="${yMid - rowH / 2}" width="${W}" height="${rowH}" fill="#f8fafc" rx="4"/>`;
    }
    html += `<text x="${leftX - 14}" y="${yMid + 4}" text-anchor="end" font-size="12.8" fill="#1e293b" font-weight="${idx === 0 ? "700" : "500"}">${spec.label}</text>`;

    const drawSeries = (d, y, color, showText) => {
      const xLo = xScale(d.lo);
      const xHi = xScale(d.hi);
      const xVal = xScale(d.val);
      html += `<line x1="${xLo}" y1="${y}" x2="${xHi}" y2="${y}" stroke="${color}" stroke-width="2.4" stroke-linecap="round"/>`;
      html += `<line x1="${xLo}" y1="${y - 4}" x2="${xLo}" y2="${y + 4}" stroke="${color}" stroke-width="1.6"/>`;
      html += `<line x1="${xHi}" y1="${y - 4}" x2="${xHi}" y2="${y + 4}" stroke="${color}" stroke-width="1.6"/>`;
      html += `<circle cx="${xVal}" cy="${y}" r="5.2" fill="${color}" stroke="#ffffff" stroke-width="1.5"/>`;
      if (showText) {
        html += `<text x="${rightX + 12}" y="${y + 4}" font-size="12" font-family="var(--font-mono)" fill="${color}" font-weight="600">+${d.val.toFixed(2)} [${d.lo.toFixed(2)}, ${d.hi.toFixed(2)}]</text>`;
      }
    };

    if (mode === "primary") {
      drawSeries(spec.primary, yMid, "#d95f02", true);
    } else if (mode === "full") {
      drawSeries(spec.full, yMid, "#1f3a93", true);
    } else {
      drawSeries(spec.primary, yMid - 7, "#d95f02", false);
      drawSeries(spec.full, yMid + 8, "#1f3a93", false);
      html += `<text x="${rightX + 12}" y="${yMid - 3}" font-size="11" font-family="var(--font-mono)" fill="#d95f02">+${spec.primary.val.toFixed(2)}</text>`;
      html += `<text x="${rightX + 12}" y="${yMid + 12}" font-size="11" font-family="var(--font-mono)" fill="#1f3a93">+${spec.full.val.toFixed(2)}</text>`;
    }
  });

  svg.innerHTML = html;
}

// Calculator logic (log10 sliders)
function initCalculator() {
  const sliders = {
    sw: document.getElementById("sl-sw"),
    su: document.getElementById("sl-su"),
    pw: document.getElementById("sl-pw"),
    pu: document.getElementById("sl-pu"),
  };
  if (!sliders.sw) return;

  const fmtInt = (n) => Math.round(n).toLocaleString("en-US");

  function updateFromSliders(customNote) {
    const sw = Math.round(Math.pow(10, parseFloat(sliders.sw.value)));
    const su = Math.max(sw, Math.round(Math.pow(10, parseFloat(sliders.su.value))));
    const pw = Math.round(Math.pow(10, parseFloat(sliders.pw.value)));
    const pu = Math.max(pw, Math.round(Math.pow(10, parseFloat(sliders.pu.value))));

    document.getElementById("val-sw").textContent = `${fmtInt(sw)} tokens`;
    document.getElementById("val-su").textContent = `${fmtInt(su)} tokens`;
    document.getElementById("val-pw").textContent = `${fmtInt(pw)} tokens`;
    document.getElementById("val-pu").textContent = `${fmtInt(pu)} tokens`;

    const C = Math.log(su / sw);
    const T = Math.log(pu / pw);
    const D = Math.log(pw / sw);
    const delta = D - T;

    document.getElementById("out-C").textContent = C.toFixed(2);
    document.getElementById("out-T").textContent = T.toFixed(2);
    document.getElementById("out-D").textContent = D.toFixed(2);
    document.getElementById("out-delta").textContent = (delta >= 0 ? "+" : "") + delta.toFixed(2);

    // Map delta in [-8, +10] to [0%, 100%]
    const pct = Math.max(0, Math.min(100, ((delta + 8) / 18) * 100));
    document.getElementById("gauge-marker").style.left = `${pct}%`;

    if (customNote !== undefined) {
      document.getElementById("calc-note").textContent = customNote;
    }
  }

  function applyPreset(key) {
    const p = PRESETS[key];
    if (!p) return;
    sliders.sw.value = Math.log10(p.sw).toFixed(3);
    sliders.su.value = Math.log10(p.su).toFixed(3);
    sliders.pw.value = Math.log10(p.pw).toFixed(3);
    sliders.pu.value = Math.log10(p.pu).toFixed(3);
    document.querySelectorAll(".preset-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.preset === key);
    });
    updateFromSliders(p.note);
  }

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });

  Object.values(sliders).forEach((sl) => {
    sl.addEventListener("input", () => {
      document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
      updateFromSliders("Custom lengths — notice how delegating a proof into named lemmas lowers |P|w while keeping |P|u fixed, lowering δ = D − T.");
    });
  });

  applyPreset("mvt");
}

document.addEventListener("DOMContentLoaded", () => {
  // Explorer Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === target));
    });
  });

  // Robustness Sample Switcher
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      renderForestPlot(btn.dataset.mode);
    });
  });
  renderForestPlot("both");

  // Calculator
  initCalculator();

  // Lightbox Zoom
  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  const lbCap = document.getElementById("lightbox-cap");
  document.querySelectorAll(".figure-img-wrap").forEach((wrap) => {
    wrap.addEventListener("click", () => {
      const img = wrap.querySelector("img");
      const cap = wrap.parentElement.querySelector(".figure-caption");
      lbImg.src = img.src;
      lbImg.alt = img.alt;
      lbCap.innerHTML = cap ? cap.innerHTML : "";
      lb.classList.add("open");
    });
  });
  document.getElementById("lightbox-close").addEventListener("click", () => lb.classList.remove("open"));
  lb.addEventListener("click", (e) => {
    if (e.target === lb) lb.classList.remove("open");
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") lb.classList.remove("open");
  });

  // Copy buttons
  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.dataset.copyTarget);
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.textContent.trim());
        const prev = btn.textContent;
        btn.textContent = "Copied!";
        setTimeout(() => {
          btn.textContent = prev;
        }, 1800);
      } catch {
        // Fallback selection
        const range = document.createRange();
        range.selectNodeContents(target);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
      }
    });
  });
});
