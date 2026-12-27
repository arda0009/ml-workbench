(() => {
  "use strict";

  const CLASS_COLORS = ["#22d3ee", "#fb7185", "#fbbf24"];
  const CLASS_NAMES = ["Sınıf A", "Sınıf B", "Sınıf C"];

  // Seeded pseudo-random generator for reproducible resets
  function makeRng(seed) {
    let s = seed >>> 0;
    return () => {
      s = (1664525 * s + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  function gaussian(rng) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  function generateDataset(type, n, noise, seed) {
    const rng = makeRng(seed);
    const pts = [];

    if (type === "moons") {
      const half = Math.floor(n / 2);
      for (let i = 0; i < n; i++) {
        const c = i < half ? 0 : 1;
        const t = ((c === 0 ? i : i - half) / Math.max(1, half)) * Math.PI;
        const bx = c === 0 ? Math.cos(t) - 0.35 : 1 - Math.cos(t) - 0.35;
        const by = c === 0 ? Math.sin(t) - 0.15 : 0.45 - Math.sin(t);
        pts.push({
          x1: bx + gaussian(rng) * noise,
          x2: by + gaussian(rng) * noise,
          y: c,
        });
      }
      return { task: "classification", classes: 2, pts };
    }

    if (type === "iris") {
      const centers = [
        [-1.05, -0.95],
        [0.05, 0.15],
        [1.1, 1.0],
      ];
      for (let i = 0; i < n; i++) {
        const c = i % 3;
        const [cx, cy] = centers[c];
        pts.push({
          x1: cx + gaussian(rng) * (noise * 1.45),
          x2: cy + gaussian(rng) * (noise * 1.45),
          y: c,
        });
      }
      return { task: "classification", classes: 3, pts };
    }

    if (type === "spiral") {
      const per = Math.floor(n / 3);
      for (let c = 0; c < 3; c++) {
        for (let i = 0; i < per; i++) {
          const r = (i / Math.max(1, per)) * 1.65;
          const ang = (i / Math.max(1, per)) * 3.8 + (c * 2 * Math.PI) / 3;
          pts.push({
            x1: r * Math.cos(ang) + gaussian(rng) * noise * 0.55,
            x2: r * Math.sin(ang) + gaussian(rng) * noise * 0.55,
            y: c,
          });
        }
      }
      return { task: "classification", classes: 3, pts };
    }

    // Polynomial regression: y in [-1.8, 1.8] stored in pt.y, plotted as (x1, y)
    for (let i = 0; i < n; i++) {
      const x1 = -1.85 + (3.7 * i) / Math.max(1, n - 1) + gaussian(rng) * 0.05;
      const trueY = 0.35 * x1 * x1 * x1 - 0.85 * x1 + 0.15 * x1 * x1 + 0.1;
      const y = trueY + gaussian(rng) * (noise * 1.3);
      pts.push({ x1, x2: y, y });
    }
    return { task: "regression", classes: 1, pts };
  }

  function splitData(pts, testRatio, seed) {
    const rng = makeRng(seed + 7919);
    const idx = pts.map((_, i) => i);
    for (let i = idx.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [idx[i], idx[j]] = [idx[j], idx[i]];
    }
    const nTest = Math.max(6, Math.round(pts.length * testRatio));
    const testSet = new Set(idx.slice(0, nTest));
    const train = [];
    const test = [];
    pts.forEach((p, i) => {
      if (testSet.has(i)) test.push(p);
      else train.push(p);
    });
    return { train, test };
  }

  // --- REAL ML MODELS ---

  // 1. K-Nearest Neighbors (Classification & Regression)
  function trainKNN(train, task, numClasses, k) {
    return {
      predictProba(x1, x2) {
        const dists = train.map((p) => {
          const dx = p.x1 - x1;
          const dy = task === "regression" ? 0 : p.x2 - x2;
          return { d: Math.hypot(dx, dy), y: p.y };
        });
        dists.sort((a, b) => a.d - b.d);
        const top = dists.slice(0, Math.min(k, dists.length));
        if (task === "regression") {
          const avg = top.reduce((s, o) => s + o.y, 0) / Math.max(1, top.length);
          return [avg];
        }
        const counts = new Array(numClasses).fill(0);
        for (const item of top) {
          counts[item.y] += 1 / (item.d + 0.05);
        }
        const sum = counts.reduce((s, v) => s + v, 0) || 1;
        return counts.map((v) => v / sum);
      },
      predict(x1, x2) {
        const out = this.predictProba(x1, x2);
        if (task === "regression") return out[0];
        let best = 0;
        for (let i = 1; i < out.length; i++) if (out[i] > out[best]) best = i;
        return best;
      },
    };
  }

  // 2. Decision Tree (Gini impurity) + Bagged Random Forest
  function giniImpurity(rows, numClasses) {
    if (!rows.length) return 0;
    const counts = new Array(numClasses).fill(0);
    for (const r of rows) counts[r.y]++;
    let imp = 1;
    for (const c of counts) {
      const p = c / rows.length;
      imp -= p * p;
    }
    return imp;
  }

  function buildTree(rows, numClasses, depth, maxDepth, rng) {
    if (!rows.length) return { leaf: true, probs: new Array(numClasses).fill(1 / numClasses) };
    const counts = new Array(numClasses).fill(0);
    for (const r of rows) counts[r.y]++;
    const probs = counts.map((c) => c / rows.length);

    if (depth >= maxDepth || rows.length < 6 || probs.some((p) => p === 1)) {
      return { leaf: true, probs };
    }

    let bestGain = 0;
    let bestSplit = null;
    const parentGini = giniImpurity(rows, numClasses);
    const features = ["x1", "x2"];

    for (const feat of features) {
      // Sample up to 14 candidate thresholds cleanly
      const vals = rows.map((r) => r[feat]).sort((a, b) => a - b);
      const step = Math.max(1, Math.floor(vals.length / 12));
      for (let i = step; i < vals.length; i += step) {
        const thr = 0.5 * (vals[i - 1] + vals[i]) + (rng() - 0.5) * 0.01;
        const left = [];
        const right = [];
        for (const r of rows) {
          if (r[feat] <= thr) left.push(r);
          else right.push(r);
        }
        if (!left.length || !right.length) continue;
        const weighted =
          (left.length / rows.length) * giniImpurity(left, numClasses) +
          (right.length / rows.length) * giniImpurity(right, numClasses);
        const gain = parentGini - weighted;
        if (gain > bestGain) {
          bestGain = gain;
          bestSplit = { feat, thr, left, right };
        }
      }
    }

    if (!bestSplit || bestGain <= 1e-5) {
      return { leaf: true, probs };
    }

    return {
      leaf: false,
      feat: bestSplit.feat,
      thr: bestSplit.thr,
      left: buildTree(bestSplit.left, numClasses, depth + 1, maxDepth, rng),
      right: buildTree(bestSplit.right, numClasses, depth + 1, maxDepth, rng),
    };
  }

  function evalTree(node, x1, x2) {
    let cur = node;
    while (!cur.leaf) {
      const val = cur.feat === "x1" ? x1 : x2;
      cur = val <= cur.thr ? cur.left : cur.right;
    }
    return cur.probs;
  }

  function trainForest(train, numClasses, nTrees, maxDepth) {
    const rng = makeRng(42 + nTrees * 17);
    const trees = [];
    for (let t = 0; t < nTrees; t++) {
      const sample = [];
      for (let i = 0; i < train.length; i++) {
        sample.push(train[Math.floor(rng() * train.length)]);
      }
      trees.push(buildTree(sample, numClasses, 0, maxDepth, rng));
    }
    return {
      predictProba(x1, x2) {
        const sum = new Array(numClasses).fill(0);
        for (const tr of trees) {
          const p = evalTree(tr, x1, x2);
          for (let c = 0; c < numClasses; c++) sum[c] += p[c];
        }
        return sum.map((v) => v / trees.length);
      },
      predict(x1, x2) {
        const p = this.predictProba(x1, x2);
        let best = 0;
        for (let i = 1; i < p.length; i++) if (p[i] > p[best]) best = i;
        return best;
      },
    };
  }

  // 3. Softmax / Logistic Regression via Gradient Descent
  function trainLogistic(train, numClasses, lr, epochs) {
    const W = Array.from({ length: numClasses }, () => [0, 0]);
    const b = new Array(numClasses).fill(0);
    const N = Math.max(1, train.length);

    function softmax(x1, x2) {
      const logits = W.map((w, c) => w[0] * x1 + w[1] * x2 + b[c]);
      const mx = Math.max(...logits);
      const exps = logits.map((z) => Math.exp(z - mx));
      const sum = exps.reduce((s, v) => s + v, 0) || 1;
      return exps.map((v) => v / sum);
    }

    for (let ep = 0; ep < epochs; ep++) {
      const gW = Array.from({ length: numClasses }, () => [0, 0]);
      const gb = new Array(numClasses).fill(0);
      for (const p of train) {
        const probs = softmax(p.x1, p.x2);
        for (let c = 0; c < numClasses; c++) {
          const err = probs[c] - (p.y === c ? 1 : 0);
          gW[c][0] += err * p.x1;
          gW[c][1] += err * p.x2;
          gb[c] += err;
        }
      }
      for (let c = 0; c < numClasses; c++) {
        W[c][0] -= (lr * gW[c][0]) / N + 0.001 * W[c][0];
        W[c][1] -= (lr * gW[c][1]) / N + 0.001 * W[c][1];
        b[c] -= (lr * gb[c]) / N;
      }
    }

    return {
      predictProba(x1, x2) {
        return softmax(x1, x2);
      },
      predict(x1, x2) {
        const p = softmax(x1, x2);
        let best = 0;
        for (let i = 1; i < p.length; i++) if (p[i] > p[best]) best = i;
        return best;
      },
    };
  }

  // 4. Polynomial Ridge Regression (Closed-form Normal Equations + Gaussian Elimination)
  function solveLinearSystem(A, b) {
    const n = A.length;
    const M = A.map((row, i) => [...row, b[i]]);
    for (let col = 0; col < n; col++) {
      let pivot = col;
      for (let r = col + 1; r < n; r++) {
        if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
      }
      [M[col], M[pivot]] = [M[pivot], M[col]];
      const div = Math.abs(M[col][col]) < 1e-8 ? 1e-8 : M[col][col];
      for (let j = col; j <= n; j++) M[col][j] /= div;
      for (let r = 0; r < n; r++) {
        if (r === col) continue;
        const factor = M[r][col];
        for (let j = col; j <= n; j++) M[r][j] -= factor * M[col][j];
      }
    }
    return M.map((row) => row[n]);
  }

  function trainPolyRegression(train, degree, lambda) {
    const m = degree + 1;
    const XtX = Array.from({ length: m }, () => new Array(m).fill(0));
    const Xty = new Array(m).fill(0);

    for (const p of train) {
      const phi = [];
      let v = 1;
      for (let d = 0; d < m; d++) {
        phi.push(v);
        v *= p.x1;
      }
      for (let i = 0; i < m; i++) {
        Xty[i] += phi[i] * p.y;
        for (let j = 0; j < m; j++) XtX[i][j] += phi[i] * phi[j];
      }
    }
    for (let i = 1; i < m; i++) XtX[i][i] += lambda;
    const w = solveLinearSystem(XtX, Xty);

    return {
      predictProba(x1) {
        return [this.predict(x1)];
      },
      predict(x1) {
        let sum = 0;
        let v = 1;
        for (let d = 0; d < m; d++) {
          sum += w[d] * v;
          v *= x1;
        }
        return sum;
      },
    };
  }

  // --- STATE & UI ---

  const state = {
    dataset: "moons",
    task: "classification",
    classes: 2,
    algo: "forest",
    seed: 101,
    nSamples: 180,
    noise: 0.18,
    testSplit: 0.25,
    params: {
      k: 5,
      nTrees: 11,
      maxDepth: 4,
      lr: 0.35,
      epochs: 180,
      degree: 3,
      lambda: 0.1,
    },
    paintClass: 0,
    probe: { x1: 0, x2: 0 },
    pts: [],
    train: [],
    test: [],
    model: null,
  };

  const els = {
    datasets: document.getElementById("ml-datasets"),
    status: document.getElementById("ml-train-status"),
    taskType: document.getElementById("ml-task-type"),
    algo: document.getElementById("ml-algo"),
    hyperBox: document.getElementById("ml-hyperparams"),
    split: document.getElementById("ml-split"),
    splitVal: document.getElementById("ml-split-val"),
    samples: document.getElementById("ml-samples"),
    samplesVal: document.getElementById("ml-samples-val"),
    noise: document.getElementById("ml-noise"),
    noiseVal: document.getElementById("ml-noise-val"),
    regenBtn: document.getElementById("ml-regen-btn"),
    retrainBtn: document.getElementById("ml-retrain-btn"),
    benchmarkBtn: document.getElementById("ml-benchmark-all"),
    px1: document.getElementById("ml-px1"),
    px1Val: document.getElementById("ml-px1-val"),
    px2: document.getElementById("ml-px2"),
    px2Val: document.getElementById("ml-px2-val"),
    livePred: document.getElementById("ml-live-pred"),
    canvas: document.getElementById("ml-canvas"),
    canvasTitle: document.getElementById("ml-canvas-title"),
    palette: document.getElementById("ml-paint-palette"),
    metricsGrid: document.getElementById("ml-metrics-grid"),
    detailTitle: document.getElementById("ml-detail-title"),
    detailBody: document.getElementById("ml-detail-body"),
    trainTime: document.getElementById("ml-train-time"),
    leaderboard: document.getElementById("ml-leaderboard"),
  };

  function populateAlgos() {
    const options =
      state.task === "classification"
        ? [
            { id: "forest", label: "Random Forest (Torba Karar Ağaçları)" },
            { id: "knn", label: "KNN (K-En Yakın Komşu)" },
            { id: "logistic", label: "Lojistik / Softmax Regresyon" },
          ]
        : [
            { id: "poly", label: "Polinom Ridge Regresyon" },
            { id: "knn", label: "KNN Regresyon (Yerel Komşu Ortalaması)" },
          ];
    if (!options.some((o) => o.id === state.algo)) state.algo = options[0].id;
    els.algo.innerHTML = options.map((o) => `<option value="${o.id}">${o.label}</option>`).join("");
    els.algo.value = state.algo;
    renderHyperparams();
  }

  function renderHyperparams() {
    const defs = [];
    if (state.algo === "knn") {
      defs.push({ key: "k", label: "Komşu Sayısı (K)", min: 1, max: 19, step: 2 });
    } else if (state.algo === "forest") {
      defs.push({ key: "nTrees", label: "Ağaç Sayısı (n_estimators)", min: 1, max: 25, step: 2 });
      defs.push({ key: "maxDepth", label: "Maks. Ağaç Derinliği", min: 2, max: 5, step: 1 });
    } else if (state.algo === "logistic") {
      defs.push({ key: "lr", label: "Öğrenme Hızı (LR)", min: 0.05, max: 0.8, step: 0.05 });
      defs.push({ key: "epochs", label: "İterasyon (Epochs)", min: 40, max: 320, step: 20 });
    } else if (state.algo === "poly") {
      defs.push({ key: "degree", label: "Polinom Derecesi", min: 1, max: 5, step: 1 });
      defs.push({ key: "lambda", label: "L2 Ridge Cezası (λ)", min: 0, max: 2, step: 0.1 });
    }

    els.hyperBox.innerHTML = defs.map((d) => `
      <div class="ml-slider-group">
        <div class="ml-row-between">
          <span>${d.label}</span>
          <strong class="ml-mono" data-hp-val="${d.key}">${state.params[d.key]}</strong>
        </div>
        <input type="range" data-hp="${d.key}" min="${d.min}" max="${d.max}" step="${d.step}" value="${state.params[d.key]}" />
      </div>
    `).join("");
  }

  function renderPalette() {
    if (state.task === "regression") {
      els.palette.innerHTML = `<button class="ml-pal-btn active" data-paint="0">+ Nokta Ekle (X₁, y)</button>`;
      return;
    }
    els.palette.innerHTML = Array.from({ length: state.classes }, (_, c) => `
      <button class="ml-pal-btn ${state.paintClass === c ? "active" : ""}" data-paint="${c}">
        <span style="color:${CLASS_COLORS[c]}">●</span> ${CLASS_NAMES[c]}
      </button>
    `).join("");
  }

  function trainModelByName(algoName, trainSet) {
    if (algoName === "knn") return trainKNN(trainSet, state.task, state.classes, state.params.k);
    if (algoName === "forest") return trainForest(trainSet, state.classes, state.params.nTrees, state.params.maxDepth);
    if (algoName === "logistic") return trainLogistic(trainSet, state.classes, state.params.lr, state.params.epochs);
    return trainPolyRegression(trainSet, state.params.degree, state.params.lambda);
  }

  function evaluateModel(model, dataset) {
    if (state.task === "regression") {
      const n = Math.max(1, dataset.length);
      const meanY = dataset.reduce((s, p) => s + p.y, 0) / n;
      let ssRes = 0;
      let ssTot = 0;
      let absErr = 0;
      for (const p of dataset) {
        const pred = model.predict(p.x1, p.x2);
        const err = p.y - pred;
        ssRes += err * err;
        ssTot += (p.y - meanY) * (p.y - meanY);
        absErr += Math.abs(err);
      }
      const r2 = ssTot < 1e-8 ? 1 : 1 - ssRes / ssTot;
      return { r2, rmse: Math.sqrt(ssRes / n), mae: absErr / n };
    }

    const C = state.classes;
    const cm = Array.from({ length: C }, () => new Array(C).fill(0));
    let correct = 0;
    for (const p of dataset) {
      const pred = model.predict(p.x1, p.x2);
      cm[p.y][pred]++;
      if (pred === p.y) correct++;
    }
    const acc = correct / Math.max(1, dataset.length);
    let f1Sum = 0;
    for (let c = 0; c < C; c++) {
      const tp = cm[c][c];
      const fp = cm.reduce((s, row, r) => (r !== c ? s + row[c] : s), 0);
      const fn = cm[c].reduce((s, v, col) => (col !== c ? s + v : s), 0);
      const f1 = 2 * tp + fp + fn === 0 ? 0 : (2 * tp) / (2 * tp + fp + fn);
      f1Sum += f1;
    }
    return { acc, f1: f1Sum / C, cm };
  }

  function hexToRgb(hex) {
    const clean = hex.replace("#", "");
    return [
      parseInt(clean.slice(0, 2), 16),
      parseInt(clean.slice(2, 4), 16),
      parseInt(clean.slice(4, 6), 16),
    ];
  }

  function coordToCanvas(x1, x2, w, h) {
    const cx = ((x1 + 2.15) / 4.3) * w;
    const cy = h - ((x2 + 2.15) / 4.3) * h;
    return [cx, cy];
  }

  function canvasToCoord(cx, cy, w, h) {
    const x1 = (cx / w) * 4.3 - 2.15;
    const x2 = ((h - cy) / h) * 4.3 - 2.15;
    return [Math.max(-2, Math.min(2, x1)), Math.max(-2, Math.min(2, x2))];
  }

  function drawCanvas() {
    const canvas = els.canvas;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Background grid
    ctx.fillStyle = "#040812";
    ctx.fillRect(0, 0, w, h);

    if (state.task === "classification" && state.model) {
      const cols = 76;
      const rows = 44;
      const cellW = w / cols;
      const cellH = h / rows;
      const rgbs = CLASS_COLORS.map(hexToRgb);

      for (let gy = 0; gy < rows; gy++) {
        for (let gx = 0; gx < cols; gx++) {
          const [x1, x2] = canvasToCoord((gx + 0.5) * cellW, (gy + 0.5) * cellH, w, h);
          const probs = state.model.predictProba(x1, x2);
          let best = 0;
          for (let c = 1; c < probs.length; c++) if (probs[c] > probs[best]) best = c;
          const conf = probs[best];
          const [r, g, b] = rgbs[best];
          const alpha = 0.08 + conf * 0.28;
          ctx.fillStyle = `rgba(${r},${g},${b},${alpha.toFixed(3)})`;
          ctx.fillRect(gx * cellW, gy * cellH, cellW + 0.8, cellH + 0.8);
        }
      }
    }

    // Axes
    ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
    ctx.lineWidth = 1;
    const [ox, oy] = coordToCanvas(0, 0, w, h);
    ctx.beginPath();
    ctx.moveTo(0, oy);
    ctx.lineTo(w, oy);
    ctx.moveTo(ox, 0);
    ctx.lineTo(ox, h);
    ctx.stroke();

    // Regression fitted line
    if (state.task === "regression" && state.model) {
      ctx.beginPath();
      ctx.strokeStyle = "#34d399";
      ctx.lineWidth = 3;
      for (let px = 0; px <= w; px += 4) {
        const [x1] = canvasToCoord(px, 0, w, h);
        const yHat = state.model.predict(x1, 0);
        const [, py] = coordToCanvas(x1, yHat, w, h);
        if (px === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }

    // Draw Train points
    for (const p of state.train) {
      const [cx, cy] = coordToCanvas(p.x1, p.x2, w, h);
      ctx.beginPath();
      ctx.arc(cx, cy, 4.6, 0, Math.PI * 2);
      ctx.fillStyle = state.task === "regression" ? "#22d3ee" : CLASS_COLORS[p.y];
      ctx.fill();
      ctx.strokeStyle = "#030712";
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    // Draw Test points (hollow-center squares)
    for (const p of state.test) {
      const [cx, cy] = coordToCanvas(p.x1, p.x2, w, h);
      ctx.fillStyle = state.task === "regression" ? "#fbbf24" : CLASS_COLORS[p.y];
      ctx.fillRect(cx - 4.5, cy - 4.5, 9, 9);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.4;
      ctx.strokeRect(cx - 4.5, cy - 4.5, 9, 9);
    }

    // Draw live probe target
    const [tx, ty] = coordToCanvas(state.probe.x1, state.probe.x2, w, h);
    ctx.beginPath();
    ctx.arc(tx, ty, 8.5, 0, Math.PI * 2);
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(tx, ty, 3, 0, Math.PI * 2);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
  }

  function updateProbePrediction() {
    if (!state.model) return;
    const { x1, x2 } = state.probe;
    els.px1Val.textContent = x1.toFixed(2);
    els.px2Val.textContent = x2.toFixed(2);

    if (state.task === "regression") {
      const yhat = state.model.predict(x1, x2);
      els.livePred.innerHTML = `
        <div class="ml-row-between">
          <span>Tahmin Edilen ŷ:</span>
          <strong class="ml-mono">${yhat.toFixed(3)}</strong>
        </div>
      `;
      return;
    }

    const probs = state.model.predictProba(x1, x2);
    els.livePred.innerHTML = probs.map((p, c) => `
      <div class="ml-prob-row">
        <div class="ml-row-between">
          <span style="color:${CLASS_COLORS[c]};font-weight:700">${CLASS_NAMES[c]}</span>
          <span class="ml-mono">%${(p * 100).toFixed(1)}</span>
        </div>
        <div class="ml-prob-track">
          <div class="ml-prob-fill" style="width:${(p * 100).toFixed(1)}%;background:${CLASS_COLORS[c]}"></div>
        </div>
      </div>
    `).join("");
  }

  function renderMetrics(trainEval, testEval, elapsedMs) {
    els.trainTime.textContent = `${elapsedMs.toFixed(1)} ms`;
    if (state.task === "regression") {
      els.metricsGrid.innerHTML = `
        <div class="ml-kpi"><span>Test R² Skoru</span><strong>${testEval.r2.toFixed(3)}</strong></div>
        <div class="ml-kpi"><span>Eğitim R² Skoru</span><strong>${trainEval.r2.toFixed(3)}</strong></div>
        <div class="ml-kpi"><span>Test RMSE</span><strong>${testEval.rmse.toFixed(3)}</strong></div>
        <div class="ml-kpi"><span>Test MAE</span><strong>${testEval.mae.toFixed(3)}</strong></div>
      `;
      els.detailTitle.textContent = "Hata Analizi (Train vs Test)";
      els.detailBody.innerHTML = `
        <table class="ml-table">
          <thead><tr><th>Küme</th><th>Örnek</th><th>R²</th><th>RMSE</th><th>MAE</th></tr></thead>
          <tbody>
            <tr><td>Eğitim (Train)</td><td>${state.train.length}</td><td>${trainEval.r2.toFixed(3)}</td><td>${trainEval.rmse.toFixed(3)}</td><td>${trainEval.mae.toFixed(3)}</td></tr>
            <tr><td>Test</td><td>${state.test.length}</td><td><strong>${testEval.r2.toFixed(3)}</strong></td><td>${testEval.rmse.toFixed(3)}</td><td>${testEval.mae.toFixed(3)}</td></tr>
          </tbody>
        </table>
      `;
      return;
    }

    els.metricsGrid.innerHTML = `
      <div class="ml-kpi"><span>Test Doğruluğu</span><strong>%${(testEval.acc * 100).toFixed(1)}</strong></div>
      <div class="ml-kpi"><span>Eğitim Doğruluğu</span><strong>%${(trainEval.acc * 100).toFixed(1)}</strong></div>
      <div class="ml-kpi"><span>Test Macro-F1</span><strong>%${(testEval.f1 * 100).toFixed(1)}</strong></div>
      <div class="ml-kpi"><span>Train / Test</span><strong>${state.train.length} / ${state.test.length}</strong></div>
    `;
    els.detailTitle.textContent = "Karışıklık Matrisi (Test Kümesi)";
    const cm = testEval.cm;
    els.detailBody.innerHTML = `
      <table class="ml-cm-table">
        <thead>
          <tr>
            <th>Gerçek \\ Tahmin</th>
            ${Array.from({ length: state.classes }, (_, c) => `<th>${CLASS_NAMES[c]}</th>`).join("")}
          </tr>
        </thead>
        <tbody>
          ${cm.map((row, r) => `
            <tr>
              <th>${CLASS_NAMES[r]}</th>
              ${row.map((val, c) => `<td class="${r === c ? "ml-cm-diag" : ""}">${val}</td>`).join("")}
            </tr>
          `).join("")}
        </tbody>
      </table>
    `;
  }

  function runBenchmarkAll() {
    const algos =
      state.task === "classification"
        ? [
            { id: "forest", name: `Random Forest (${state.params.nTrees} ağaç)` },
            { id: "knn", name: `KNN (k=${state.params.k})` },
            { id: "logistic", name: `Lojistik/Softmax (${state.params.epochs} ep)` },
          ]
        : [
            { id: "poly", name: `Polinom Ridge (deg=${state.params.degree})` },
            { id: "knn", name: `KNN Regresyon (k=${state.params.k})` },
          ];

    const rows = algos.map((a) => {
      const t0 = performance.now();
      const mdl = trainModelByName(a.id, state.train);
      const ms = performance.now() - t0;
      const ev = evaluateModel(mdl, state.test);
      const score = state.task === "regression" ? ev.r2 : ev.acc;
      return { ...a, ms, ev, score };
    });

    rows.sort((a, b) => b.score - a.score);
    els.leaderboard.innerHTML = `
      <table class="ml-table">
        <thead>
          <tr>
            <th>Model</th>
            <th>${state.task === "regression" ? "Test R²" : "Test Accuracy"}</th>
            <th>${state.task === "regression" ? "RMSE" : "Macro-F1"}</th>
            <th>Süre</th>
          </tr>
        </thead>
        <tbody>
          ${rows.map((r, idx) => `
            <tr>
              <td>${idx === 0 ? "🏆 " : ""}${r.name}</td>
              <td><strong>${state.task === "regression" ? r.score.toFixed(3) : `%${(r.score * 100).toFixed(1)}`}</strong></td>
              <td>${state.task === "regression" ? r.ev.rmse.toFixed(3) : `%${(r.ev.f1 * 100).toFixed(1)}`}</td>
              <td class="ml-mono">${r.ms.toFixed(1)} ms</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    `;
  }

  function trainAndRender() {
    const t0 = performance.now();
    state.model = trainModelByName(state.algo, state.train);
    const elapsed = performance.now() - t0;
    const trainEval = evaluateModel(state.model, state.train);
    const testEval = evaluateModel(state.model, state.test);

    els.status.textContent =
      state.task === "regression"
        ? `Eğitildi • Test R² = ${testEval.r2.toFixed(3)}`
        : `Eğitildi • Test Doğruluğu = %${(testEval.acc * 100).toFixed(1)}`;

    drawCanvas();
    updateProbePrediction();
    renderMetrics(trainEval, testEval, elapsed);
    runBenchmarkAll();
  }

  function rebuildData() {
    const gen = generateDataset(state.dataset, state.nSamples, state.noise, state.seed);
    state.task = gen.task;
    state.classes = gen.classes;
    state.pts = gen.pts;
    const split = splitData(state.pts, state.testSplit, state.seed);
    state.train = split.train;
    state.test = split.test;

    els.taskType.textContent = state.task === "regression" ? "Regresyon" : `${state.classes}-Sınıf`;
    els.canvasTitle.textContent =
      state.task === "regression"
        ? "Polinom / Yerel Regresyon Eğrisi & Artık Dağılımı"
        : "2D Karar Sınırı & Train/Test Dağılımı";
    populateAlgos();
    renderPalette();
    trainAndRender();
  }

  // Events
  els.datasets.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-ds]");
    if (!btn) return;
    state.dataset = btn.dataset.ds;
    document.querySelectorAll(".ml-ds-btn").forEach((b) => b.classList.toggle("active", b === btn));
    rebuildData();
  });

  els.algo.addEventListener("change", () => {
    state.algo = els.algo.value;
    renderHyperparams();
    trainAndRender();
  });

  els.hyperBox.addEventListener("input", (e) => {
    const inp = e.target.closest("[data-hp]");
    if (!inp) return;
    const key = inp.dataset.hp;
    state.params[key] = Number(inp.value);
    const lbl = els.hyperBox.querySelector(`[data-hp-val="${key}"]`);
    if (lbl) lbl.textContent = state.params[key];
    trainAndRender();
  });

  els.split.addEventListener("input", () => {
    state.testSplit = Number(els.split.value) / 100;
    els.splitVal.textContent = `%${els.split.value}`;
    const split = splitData(state.pts, state.testSplit, state.seed);
    state.train = split.train;
    state.test = split.test;
    trainAndRender();
  });

  els.samples.addEventListener("input", () => {
    state.nSamples = Number(els.samples.value);
    els.samplesVal.textContent = state.nSamples;
    rebuildData();
  });

  els.noise.addEventListener("input", () => {
    state.noise = Number(els.noise.value);
    els.noiseVal.textContent = state.noise.toFixed(2);
    rebuildData();
  });

  els.regenBtn.addEventListener("click", () => {
    state.seed += 37;
    rebuildData();
  });

  els.retrainBtn.addEventListener("click", trainAndRender);
  els.benchmarkBtn.addEventListener("click", runBenchmarkAll);

  els.px1.addEventListener("input", () => {
    state.probe.x1 = Number(els.px1.value);
    drawCanvas();
    updateProbePrediction();
  });
  els.px2.addEventListener("input", () => {
    state.probe.x2 = Number(els.px2.value);
    drawCanvas();
    updateProbePrediction();
  });

  els.palette.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-paint]");
    if (!btn) return;
    state.paintClass = Number(btn.dataset.paint);
    renderPalette();
  });

  els.canvas.addEventListener("click", (e) => {
    const rect = els.canvas.getBoundingClientRect();
    const cx = ((e.clientX - rect.left) / rect.width) * els.canvas.width;
    const cy = ((e.clientY - rect.top) / rect.height) * els.canvas.height;
    const [x1, x2] = canvasToCoord(cx, cy, els.canvas.width, els.canvas.height);

    // Move live predictor probe AND append training point
    state.probe = { x1, x2 };
    els.px1.value = x1.toFixed(2);
    els.px2.value = x2.toFixed(2);

    const newPt = state.task === "regression" ? { x1, x2, y: x2 } : { x1, x2, y: state.paintClass };
    state.pts.push(newPt);
    state.train.push(newPt);
    trainAndRender();
  });

  // Init
  rebuildData();
})();
