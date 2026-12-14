
"use strict";
/* Nếu JS gặp lỗi, hiển thị ngay trong ô biểu đồ thay vì để ô trống câm. */
window.addEventListener("error", function (e) {
  var box = document.querySelector(".lab-plot");
  if (box && !box.dataset.jsErr) {
    box.dataset.jsErr = "1";
    var p = document.createElement("p");
    p.className = "js-error";
    p.textContent = "Lỗi JavaScript: " + (e.message || "không rõ") + " (dòng " + (e.lineno || "?") + ")";
    box.insertBefore(p, box.firstChild);
  }
});

/* ══ Lab: bảng 119 ứng viên split + 6 cây đã train — traverse JSON, không .fit() ══ */
(() => {
  /* ── Nạp JSON nhúng (guard nếu thiếu / sai cấu trúc) ── */
  let data;
  try {
    const el = document.getElementById("lesson-data");
    if (!el) throw new Error("thiếu thẻ script#lesson-data");
    data = JSON.parse(el.textContent);
    if (!data || !data.meta || !Array.isArray(data.root_candidates) || !data.trees) {
      throw new Error("lesson-data rỗng hoặc sai cấu trúc");
    }
  } catch (err) {
    const box = document.querySelector(".lab-plot");
    if (box) {
      const p = document.createElement("p");
      p.className = "js-error";
      p.textContent = "Không nạp được JSON nhúng: " + err.message;
      box.insertBefore(p, box.firstChild);
    }
    return;
  }

  const canvas = document.getElementById("candChart");
  const ctx = canvas.getContext("2d");
  const treeSvg = document.getElementById("treeSvg");
  const selCrit = document.getElementById("criterion");
  const selDepth = document.getElementById("maxDepth");
  const selSort = document.getElementById("sortSel");
  const sortLabel = document.getElementById("sortLabel");
  const configLabel = document.getElementById("configLabel");
  const treeCfgLabel = document.getElementById("treeCfgLabel");
  const expText = document.getElementById("expText");
  const candBody = document.getElementById("candBody");
  const candDetail = document.getElementById("candDetail");
  const roCfg = document.getElementById("roCfg");
  const roTrain = document.getElementById("roTrain");
  const roTest = document.getElementById("roTest");
  const roDepth = document.getElementById("roDepth");
  const roLeaves = document.getElementById("roLeaves");
  const roNodes = document.getElementById("roNodes");
  const roImp0 = document.getElementById("roImp0");
  const roImp1 = document.getElementById("roImp1");
  const classes = data.meta.class_names;

  const BEST = data.root_candidates[0];          // petal length ≤ 2.45, wg=0.333333
  const TOP = data.root_candidates.slice(0, 10); // top 10 theo impurity_decrease
  let selected = BEST;
  const keyOf = (c, d) => c + "_depth_" + d;

  /* ── Màu theo CSS token (hỗ trợ dark mode) ── */
  function theme() {
    const cs = getComputedStyle(document.documentElement);
    const g = n => (cs.getPropertyValue(n) || "").trim();
    return {
      c0: g("--c0") || "#1f77b4",
      c1: g("--c1") || "#ff7f0e",
      c2: g("--c2") || "#2ca02c",
      c0ink: g("--c0-ink") || g("--c0") || "#1f77b4",
      c1ink: g("--c1-ink") || g("--c1") || "#ff7f0e",
      danger: g("--danger") || "#d62728",
      success: g("--success") || "#24734d",
      muted: g("--muted") || "#5d6675",
      line: g("--line") || "#dfe4ec",
      sv: g("--sv") || "#101318",
      surface: g("--surface") || "#ffffff"
    };
  }
  function rgba(hex, a) {
    let h = String(hex).trim().replace("#", "");
    if (h.length === 3) h = h.split("").map(c => c + c).join("");
    const n = parseInt(h, 16);
    if (isNaN(n)) return "rgba(0,0,0," + a + ")";
    return "rgba(" + ((n >> 16) & 255) + "," + ((n >> 8) & 255) + "," + (n & 255) + "," + a + ")";
  }
  const classColor = (t, cls) => (cls === 0 ? t.c0 : cls === 1 ? t.c1 : t.c2);
  const classInk = (t, cls) => (cls === 0 ? t.c0ink : cls === 1 ? t.c1ink : t.c2);
  const shortF = f => String(f)
    .replace("petal length (cm)", "pl").replace("petal width (cm)", "pw")
    .replace("sepal length (cm)", "sl").replace("sepal width (cm)", "sw");
  const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const fmt = v => String(Math.round(v * 1000) / 1000);
  const isBest = c => c.feature === BEST.feature && c.threshold === BEST.threshold;
  const isSel = c => c.feature === selected.feature && c.threshold === selected.threshold;

  /* ── Thứ tự hiển thị top-10 (thành viên luôn là top 10 theo impurity_decrease) ── */
  function sortedList() {
    const arr = TOP.slice();
    if (selSort.value === "thr") arr.sort((a, b) => a.threshold - b.threshold);
    else if (selSort.value === "feat") {
      arr.sort((a, b) => a.feature === b.feature
        ? a.threshold - b.threshold
        : a.feature.localeCompare(b.feature));
    }
    return arr; // "imp": TOP đã sort sẵn theo weighted_gini tăng dần
  }

  /* ── Canvas: thanh impurity decrease của top-10 ── */
  const MARG = { l: 96, r: 78, t: 30, b: 16 };
  function drawChart(list) {
    const t = theme();
    const W = canvas.width, H = canvas.height;
    const pw = W - MARG.l - MARG.r, ph = H - MARG.t - MARG.b;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = t.muted;
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
    ctx.fillText("impurity decrease = 0.666667 − weighted gini", MARG.l, 16);
    const maxD = Math.max.apply(null, list.map(c => c.impurity_decrease));
    const rowH = ph / list.length;
    list.forEach((c, i) => {
      const y = MARG.t + i * rowH;
      const bh = Math.max(14, Math.min(26, rowH - 10));
      const w = Math.max(3, (c.impurity_decrease / maxD) * pw);
      const best = isBest(c), sel = isSel(c);
      const by = y + (rowH - bh) / 2;
      ctx.fillStyle = best ? t.success : rgba(t.c0, 0.85);
      ctx.fillRect(MARG.l, by, w, bh);
      if (sel) {
        ctx.strokeStyle = t.c0ink; ctx.lineWidth = 2;
        ctx.strokeRect(MARG.l - 1, by - 1, w + 2, bh + 2);
      }
      ctx.fillStyle = t.sv;
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.font = "11px 'JetBrains Mono', monospace";
      ctx.fillText(shortF(c.feature) + " ≤ " + c.threshold, MARG.l - 8, y + rowH / 2);
      ctx.textAlign = "left";
      ctx.fillStyle = best ? t.success : t.muted;
      ctx.fillText(c.impurity_decrease.toFixed(4), MARG.l + w + 6, y + rowH / 2);
    });
    ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
  }

  /* ── Cây nhúng: lá có counts sẵn; node trong = tổng hai con ── */
  function withCounts(node) {
    if (node.leaf) node._c = node.counts.slice();
    else {
      withCounts(node.left);
      withCounts(node.right);
      node._c = [0, 1, 2].map(i => node.left._c[i] + node.right._c[i]);
    }
    return node;
  }
  function majority(counts) {
    let b = 0;
    for (let i = 1; i < 3; i++) if (counts[i] > counts[b]) b = i;
    return b;
  }

  /* ── Sơ đồ SVG cây: layout tính từ JSON ── */
  function renderTree(tree, crit) {
    const t = theme();
    withCounts(tree);
    const NW = 150, NH = 54, HG = 24, VG = 42, PAD = 14;
    let slot = 0, maxD = 0, nextId = 0;
    (function assign(n, depth) {
      n.id = nextId++;
      n._d = depth;
      if (depth > maxD) maxD = depth;
      if (n.leaf) n._s = slot++;
      else {
        assign(n.left, depth + 1);
        assign(n.right, depth + 1);
        n._s = (n.left._s + n.right._s) / 2;
      }
    })(tree, 0);
    const nLeaves = slot;
    const Wt = Math.max(300, PAD * 2 + nLeaves * NW + (nLeaves - 1) * HG);
    const Ht = PAD * 2 + (maxD + 1) * NH + maxD * VG;
    const px = n => PAD + n._s * (NW + HG);
    const py = n => PAD + n._d * (NH + VG);
    let out = "";
    (function walk(n) {
      const x = px(n), y = py(n);
      if (!n.leaf) {
        const kids = [[n.left, "≤ " + fmt(n.threshold)], [n.right, "> " + fmt(n.threshold)]];
        for (const [ch, lab] of kids) {
          const x1 = x + NW / 2, y1 = y + NH, x2 = px(ch) + NW / 2, y2 = py(ch);
          out += '<line x1="' + x1 + '" y1="' + y1 + '" x2="' + x2 + '" y2="' + y2 +
            '" stroke="' + t.line + '" stroke-width="1.5"/>';
          if (n._d <= 1) {
            out += '<text x="' + ((x1 + x2) / 2) + '" y="' + ((y1 + y2) / 2 - 3) +
              '" text-anchor="middle" font-family=\'JetBrains Mono\',monospace\' font-size="9.5" fill="' +
              t.muted + '">' + esc(lab) + "</text>";
          }
        }
      }
      const maj = majority(n._c);
      const fill = rgba(classColor(t, maj), 0.16);
      const stroke = rgba(classColor(t, maj), 0.9);
      out += '<rect x="' + x + '" y="' + y + '" width="' + NW + '" height="' + NH +
        '" rx="9" fill="' + fill + '" stroke="' + stroke + '" stroke-width="1.6"/>';
      if (n.leaf) {
        out += '<text x="' + (x + NW / 2) + '" y="' + (y + 22) +
          '" text-anchor="middle" font-family=\'Space Grotesk\',sans-serif\' font-size="12.5" font-weight="700" fill="' +
          classInk(t, n.pred) + '">' + esc(classes[n.pred]) + "</text>";
        out += '<text x="' + (x + NW / 2) + '" y="' + (y + 40) +
          '" text-anchor="middle" font-family=\'JetBrains Mono\',monospace\' font-size="10.5" fill="' +
          t.muted + '">n=' + n.n_samples + " · [" + n._c.join(",") + "]</text>";
      } else {
        out += '<text x="' + (x + NW / 2) + '" y="' + (y + 22) +
          '" text-anchor="middle" font-family=\'JetBrains Mono\',monospace\' font-size="11" font-weight="600" fill="' +
          t.sv + '">' + esc(shortF(n.feature)) + " ≤ " + fmt(n.threshold) + "</text>";
        out += '<text x="' + (x + NW / 2) + '" y="' + (y + 40) +
          '" text-anchor="middle" font-family=\'JetBrains Mono\',monospace\' font-size="10.5" fill="' +
          t.muted + '">' + esc(crit) + " " + fmt(n.impurity) + " · n=" + n.n_samples + "</text>";
      }
      if (!n.leaf) { walk(n.left); walk(n.right); }
    })(tree);
    treeSvg.setAttribute("viewBox", "0 0 " + Wt + " " + Ht);
    treeSvg.setAttribute("width", Wt);
    treeSvg.setAttribute("height", Ht);
    treeSvg.innerHTML = out;
  }

  /* ── Bảng top-10 ── */
  function renderTable(list) {
    candBody.innerHTML = list.map((c, i) => {
      const cls = (isBest(c) ? "best " : "") + (isSel(c) ? "sel" : "");
      return '<tr class="' + cls.trim() + '" data-k="' + esc(c.feature) + "|" + c.threshold + '">' +
        '<td class="num">' + (i + 1) + "</td>" +
        '<td class="mono">' + esc(c.feature) + "</td>" +
        '<td class="num">≤ ' + c.threshold + "</td>" +
        '<td class="num">' + c.n_left + " / " + c.n_right + "</td>" +
        '<td class="mono">[' + c.left_counts.join(", ") + "]</td>" +
        '<td class="mono">[' + c.right_counts.join(", ") + "]</td>" +
        '<td class="num">' + c.weighted_gini.toFixed(6) + "</td>" +
        '<td class="num">' + c.impurity_decrease.toFixed(6) + "</td></tr>";
    }).join("");
  }

  function renderDetail() {
    const c = selected;
    candDetail.textContent =
      shortF(c.feature) + " ≤ " + c.threshold +
      " · wg=" + c.weighted_gini.toFixed(6) +
      " · Δ=" + c.impurity_decrease.toFixed(6) +
      " · (" + c.n_left + "/" + c.n_right + ")" +
      " · trái [" + c.left_counts.join(",") + "] phải [" + c.right_counts.join(",") + "]" +
      (isBest(c) ? "  ← BEST trong 119 ứng viên" : "");
  }

  /* ── Render tổng ── */
  function renderAll() {
    const list = sortedList();
    drawChart(list);
    renderTable(list);
    renderDetail();
    const sortNames = { imp: "impurity_decrease ↓", thr: "threshold ↑", feat: "feature A→Z" };
    sortLabel.textContent = sortNames[selSort.value] || "impurity_decrease ↓";

    const c = selCrit.value, d = selDepth.value;
    const model = data.trees[keyOf(c, d)];
    if (!model) return;
    renderTree(model.tree, c);
    const cfg = c + " · depth=" + d;
    configLabel.textContent = cfg;
    treeCfgLabel.textContent = cfg;
    roCfg.textContent = cfg;
    roTrain.textContent = model.train_acc.toFixed(4);
    roTest.textContent = model.test_acc.toFixed(4);
    roDepth.textContent = String(model.tree_depth);
    roLeaves.textContent = String(model.n_leaves);
    roNodes.textContent = String(model.n_nodes);
    roImp0.textContent = (model.feature_importances[0] * 100).toFixed(1) + "%";
    roImp1.textContent = (model.feature_importances[1] * 100).toFixed(1) + "%";
    expText.textContent = model.export_text;
  }

  /* ── Chọn ứng viên: nhấp canvas ── */
  canvas.addEventListener("click", ev => {
    const list = sortedList();
    const rect = canvas.getBoundingClientRect();
    const my = (ev.clientY - rect.top) * (canvas.height / rect.height);
    const ph = canvas.height - MARG.t - MARG.b;
    const rowH = ph / list.length;
    const idx = Math.floor((my - MARG.t) / rowH);
    if (idx >= 0 && idx < list.length) {
      selected = list[idx];
      renderAll();
    }
  });

  /* ── Chọn ứng viên: nhấp dòng bảng ── */
  candBody.addEventListener("click", ev => {
    const tr = ev.target.closest ? ev.target.closest("tr") : null;
    if (!tr || !tr.dataset.k) return;
    const sep = tr.dataset.k.lastIndexOf("|");
    const f = tr.dataset.k.slice(0, sep);
    const th = Number(tr.dataset.k.slice(sep + 1));
    const c = data.root_candidates.find(x => x.feature === f && x.threshold === th);
    if (c) { selected = c; renderAll(); }
  });

  /* ── Đổi cấu hình / thứ tự ── */
  for (const s of [selCrit, selDepth, selSort]) s.addEventListener("change", renderAll);

  /* ── Dark mode: vẽ lại khi hệ thống đổi giao diện ── */
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  const onTheme = () => renderAll();
  if (mq.addEventListener) mq.addEventListener("change", onTheme);
  else if (mq.addListener) mq.addListener(onTheme);

  renderAll();
})();

/* ── Nút Copy cho code / output ── */
document.querySelectorAll(".snippet, .terminal").forEach(box => {
  const head = box.querySelector("header");
  const pre = box.querySelector("pre");
  if (!head || !pre) return;
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "copy-btn";
  btn.textContent = "Copy";
  btn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(pre.textContent);
      btn.textContent = "Đã copy";
    } catch (err) {
      const range = document.createRange();
      range.selectNodeContents(pre);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      btn.textContent = "Đã chọn — Ctrl+C";
    }
    setTimeout(() => { btn.textContent = "Copy"; }, 1500);
  });
  head.appendChild(btn);
});

/* ── Tiến độ lesson (lưu trong trình duyệt) ── */
const boxes = [...document.querySelectorAll("#tasklist input[type=checkbox]")];
function $(id) { return document.getElementById(id); }
function updateProgress() {
  const n = boxes.filter(b => b.checked).length;
  $("pCount").textContent = `${n}/${boxes.length}`;
  $("pFill").style.width = `${(n / boxes.length) * 100}%`;
  try { localStorage.setItem("l62-progress", JSON.stringify(boxes.map(b => b.checked))); } catch (e) {}
}
try {
  const saved = JSON.parse(localStorage.getItem("l62-progress") || "null");
  if (Array.isArray(saved)) boxes.forEach((b, i) => { b.checked = !!saved[i]; });
} catch (e) {}
boxes.forEach(b => b.addEventListener("change", updateProgress));
updateProgress();

/* ── Hiện/ẩn đáp án ── */
document.querySelectorAll(".reveal-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    const answer = document.getElementById(btn.dataset.answer);
    const open = answer.hidden;
    answer.hidden = !open;
    btn.setAttribute("aria-expanded", String(open));
    btn.textContent = open ? "Ẩn đáp án" : "Hiện đáp án";
  });
});
