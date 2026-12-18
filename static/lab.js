"use strict";
const hosted = document.body.dataset.hosted === "1";
const maxMB = Number(document.body.dataset.maxMb);
let completedRequest;
const $ = (s) => document.querySelector(s);
const all = (s) => [...document.querySelectorAll(s)];
const icons = {
  help: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 4 3c-1 .4-1 1-1 2m0 3h.01",
  upload: "M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5",
  download: "M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5",
  lock: "M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3m-4 4v3",
  book: "M5 3h11l3 3v15H5zM9 10h6m-6 4h6m-6 4h4",
  expand: "M4 9V4h5m6 0h5v5m0 6v5h-5M9 20H4v-5",
  reset: "M4 4v6h6M4 10a8.5 8.5 0 1 1 1 7",
  tune: "M3 6h4m4 0h10M3 18h10m4 0h4M3 12h12m4 0h2M7 4h4v4H7zM13 16h4v4h-4zM15 10h4v4h-4z",
};
all("[data-icon]").forEach(
  (i) =>
    (i.innerHTML =
      '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="' +
      icons[i.dataset.icon] +
      '"/></svg>'),
);
const steps = [
  [
    "gray",
    "Gray",
    "Grayscale",
    "Convert the page into a single channel of brightness values.",
  ],
  [
    "filtered",
    "Denoise",
    "Filtered",
    "Suppress noise while preserving thin pen strokes. Compare the median and Gaussian filters.",
  ],
  [
    "corrected",
    "Lighting",
    "Corrected lighting",
    "Estimate paper brightness with a large closing kernel, then divide out broad shadows.",
  ],
  [
    "enhanced",
    "CLAHE",
    "Local contrast",
    "Increase local contrast across an 8 × 8 tile grid. A clip limit of zero disables this step.",
  ],
  [
    "deskewed",
    "Deskew",
    "Straightened",
    "Use the ink mask to estimate the rotation that aligns the writing with horizontal rows.",
  ],
  [
    "binary",
    "Binary",
    "Thresholded ink",
    "Show thresholded ink in white, rotated into the same frame as the straightened page.",
  ],
  [
    "mask",
    "Clean",
    "Clean ink mask",
    "Apply optional opening and remove connected components below the minimum area.",
  ],
  [
    "grouped",
    "Group",
    "Grouped strokes",
    "Expand strokes vertically, then close horizontal gaps between neighboring letters and words.",
  ],
  [
    "regions",
    "Regions",
    "Line regions",
    "Fit a box around the ink in each candidate line. Reduce the closing width to split distant words.",
  ],
];
const form = $("#params"),
  sample = $("#sample"),
  page = $("#page");
let selected = 8,
  run = null,
  file = null,
  seq = 0,
  timer,
  controller;
function showStage(n) {
  selected = n;
  const [key, , title, help] = steps[n];
  $("#outputTitle").textContent = title;
  $("#step").textContent = n + 1 + " / " + steps.length;
  $("#explanation").textContent = help;
  all("#stages button").forEach((b, i) => {
    b.classList.toggle("active", i === n);
    b.setAttribute("aria-pressed", i === n);
  });
  if (run) {
    $("#after").src = run.stages[key];
    $("#after").alt = title;
    $("#count").textContent =
      n === 8 ? run.stats.lines + " detected" : "Stage " + (n + 1);
  }
}
steps.forEach((s, i) => {
  const b = document.createElement("button");
  b.innerHTML = "<b>0" + (i + 1) + "</b>" + s[1];
  b.onclick = () => showStage(i);
  $("#stages").append(b);
});
function readSettings() {
  const s = {};
  form.querySelectorAll("select,input").forEach((e) => {
    s[e.name] =
      e.type === "checkbox"
        ? e.checked
        : e.type === "range" || e.hasAttribute("data-num")
          ? Number(e.value)
          : e.value;
    if (e.type === "range") e.previousElementSibling.textContent = e.value;
  });
  all(".local").forEach((l) => (l.hidden = s.threshold !== "local"));
  $("#global").hidden = s.threshold !== "global";
  $("#kernel").hidden = s.denoise === "none";
  return s;
}
const fixed = (v, d = 3) => (v == null ? "—" : v.toFixed(d));
function render() {
  const { stats: s, metrics: m, regions, stages, pages } = run;
  $("#before").src = stages.input;
  $("#resolution").textContent = s.width + " × " + s.height + " px";
  if (pages > 1 && page.options.length !== pages) {
    page.replaceChildren();
    for (let i = 1; i <= pages; i++) page.add(new Option("Page " + i, i));
  }
  page.hidden = pages === 1;
  showStage(selected);
  const metrics = m
    ? [
        ["Line F1", fixed(m.f1)],
        ["Ink F1", fixed(m.ink_f1)],
        ["PSNR", fixed(m.psnr, 2) + " dB"],
        ["SSIM", fixed(m.ssim)],
      ]
    : [
        ["Line boxes", s.lines],
        ["Components", s.components],
        ["Ink coverage", s.ink_pct + "%"],
        ["Brightness", s.brightness],
      ];
  metrics.push(
    ["Correction", s.rotation + "°"],
    ["Runtime", fixed(s.ms, 1) + " ms"],
  );
  $("#metrics").innerHTML = metrics
    .map(
      ([label, v]) =>
        "<div><span>" + label + "</span><strong>" + v + "</strong></div>",
    )
    .join("");
  $("#reference").textContent = m
    ? "Line precision " +
      fixed(m.precision) +
      "  ·  Recall " +
      fixed(m.recall) +
      "  ·  MSE " +
      fixed(m.mse, 1) +
      "  ·  Residual angle " +
      fixed(m.angle_error, 2) +
      "°  ·  " +
      s.components +
      " components"
    : "No reference for this upload. Accuracy metrics require a matched clean page and annotated lines.";
  $("#boxes").innerHTML = regions
    .map(
      (r, i) =>
        "<tr>" +
        [
          i + 1,
          r.x,
          r.y,
          r.width,
          r.height,
          r.area,
          fixed(100 * r.density, 1) + "%",
          r.components,
        ]
          .map((v) => "<td>" + v + "</td>")
          .join("") +
        "</tr>",
    )
    .join("");
}
function refresh(wait = 0) {
  const current = ++seq;
  clearTimeout(timer);
  controller?.abort();
  $("#error").hidden = true;
  $("#status").textContent = "Processing…";
  $("#status").className = "busy";
  $("#export").disabled = true;
  const body = new FormData();
  body.set("settings", JSON.stringify(readSettings()));
  if (file) {
    body.set("file", file);
    body.set("page", page.value || 1);
  } else body.set("sample", sample.value);
  timer = setTimeout(async () => {
    controller = new AbortController();
    try {
      const res = await fetch("/api/analyze", {
        method: "POST",
        body,
        signal: controller.signal,
      });
      if (res.status === 413)
        throw Error("Choose a file up to " + maxMB + " MB.");
      if (!res.headers.get("content-type")?.includes("application/json"))
        throw Error("The server could not process this page. Please retry.");
      const data = await res.json();
      if (current !== seq) return;
      if (!res.ok) throw Error(data.error || "Unable to process the page.");
      completedRequest = body;
      run = data;
      render();
      $("#status").textContent = hosted ? "Processed" : "Processed locally";
      $("#status").className = "";
      $("#export").disabled = false;
    } catch (err) {
      if (current !== seq) return;
      $("#status").textContent = "Check input";
      $("#error").textContent =
        err.message + " The previous preview is unchanged.";
      $("#error").hidden = false;
    }
  }, wait);
}
function useFile(f) {
  if (!f) return;
  if (f.size > maxMB * 1024 * 1024) {
    $("#error").textContent = "Choose a file up to " + maxMB + " MB.";
    $("#error").hidden = false;
    return;
  }
  file = f;
  $("#custom")?.remove();
  const custom = new Option(f.name, "custom", true, true);
  custom.id = "custom";
  sample.add(custom, 0);
  sample.value = "custom";
  page.replaceChildren();
  page.hidden = true;
  refresh();
}
sample.onchange = () => {
  if (sample.value !== "custom") {
    file = null;
    $("#custom")?.remove();
    page.hidden = true;
    page.replaceChildren();
    refresh();
  }
};
page.onchange = () => refresh();
$("#upload").onclick = () => $("#file").click();
$("#file").onchange = (e) => {
  useFile(e.target.files[0]);
  e.target.value = "";
};
window.ondragover = (e) => {
  e.preventDefault();
  document.body.classList.add("drag");
};
window.ondragleave = () => document.body.classList.remove("drag");
window.ondrop = (e) => {
  e.preventDefault();
  document.body.classList.remove("drag");
  if (e.dataTransfer.files.length) {
    switchTab(false);
    useFile(e.dataTransfer.files[0]);
  }
};
form.oninput = () => refresh(230);
$("#reset").onclick = () => {
  form.reset();
  refresh();
};
function switchTab(bench) {
  $("#lab").hidden = bench;
  $("#bench").hidden = !bench;
  $("#labtab").classList.toggle("active", !bench);
  $("#benchtab").classList.toggle("active", bench);
  window.scrollTo(0, 0);
}
$("#labtab").onclick = () => switchTab(false);
$("#benchtab").onclick = () => switchTab(true);
$("#help").onclick = () => $("#guide").showModal();
$("#export").onclick = () => $("#files").showModal();
all("[data-close]").forEach(
  (b) => (b.onclick = () => b.closest("dialog").close()),
);
all("[data-zoom],.board img").forEach(
  (b) =>
    (b.onclick = () => {
      if (!run) return;
      const before = b.id === "before" || b.dataset.zoom === "input";
      $("#zoomtitle").textContent = before ? "Original" : steps[selected][2];
      $("#zoom img").src = before ? $("#before").src : $("#after").src;
      $("#zoom").showModal();
    }),
);
function download(name, href) {
  const a = document.createElement("a");
  a.download = "inklab-" + (file ? "upload" : sample.value) + "-" + name;
  a.href = href;
  a.click();
  $("#files").close();
}
function textFile(name, text) {
  const url = URL.createObjectURL(
    new Blob([text], { type: "text/plain;charset=utf-8" }),
  );
  download(name, url);
  setTimeout(() => URL.revokeObjectURL(url), 3000);
}
$("#png").onclick = async () => {
  const stage = steps[selected][0];
  if (!hosted) return download(stage + ".png", $("#after").src);
  const button = $("#png");
  const label = button.textContent;
  button.disabled = true;
  button.textContent = "Preparing PNG…";
  try {
    const body = new FormData();
    for (const [key, value] of completedRequest.entries()) body.set(key, value);
    body.set("export", stage);
    const res = await fetch("/api/analyze", { method: "POST", body });
    if (!res.ok || res.headers.get("content-type") !== "image/png")
      throw new Error("PNG export failed. Try a smaller page.");
    const url = URL.createObjectURL(await res.blob());
    download(stage + ".png", url);
    setTimeout(() => URL.revokeObjectURL(url), 3000);
  } catch (err) {
    $("#files").close();
    $("#error").textContent = err.message;
    $("#error").hidden = false;
  } finally {
    button.disabled = false;
    button.textContent = label;
  }
};
$("#json").onclick = () => {
  const { stages, ...rest } = run;
  textFile(
    "analysis.json",
    JSON.stringify(
      {
        source: file ? file.name : sample.value,
        page: +page.value || 1,
        ...rest,
      },
      null,
      2,
    ),
  );
};
$("#csv").onclick = () => {
  const keys = ["x", "y", "width", "height", "area", "density", "components"];
  textFile(
    "lines.csv",
    [
      "line," + keys.join(","),
      ...run.regions.map((r, i) => [i + 1, ...keys.map((k) => r[k])].join(",")),
    ].join("\n"),
  );
};
async function benchmarks() {
  const data = await (await fetch("/results/summary.json")).json();
  const names = {
    shadow: "Uneven lighting",
    noise: "Speckle noise",
    blur: "Motion blur",
    faint: "Faint ink",
  };
  for (const [k, r] of Object.entries(data.conditions)) {
    const card = document.createElement("div");
    card.className = "panel";
    card.innerHTML =
      "<h2>" +
      names[k] +
      "</h2><strong>" +
      fixed(r.ink_f1) +
      "</strong><span>Mean ink F1 · " +
      r.n +
      ' sheets</span><meter min="0" max="1" value="' +
      r.ink_f1 +
      '"></meter>';
    $("#cases").append(card);
  }
  for (const [k, r] of Object.entries(data.configs)) {
    const tr = document.createElement("tr");
    tr.innerHTML =
      "<td><button>" +
      k +
      "</button></td>" +
      [
        "f1",
        "ink_f1",
        "precision",
        "recall",
        "psnr",
        "ssim",
        "mse",
        "angle_error",
        "ms",
      ]
        .map(
          (v) =>
            "<td>" +
            fixed(r[v], ["psnr", "mse", "ms"].includes(v) ? 2 : 3) +
            "</td>",
        )
        .join("");
    tr.querySelector("button").onclick = () => {
      for (const [key, v] of Object.entries({
        ...data.defaults,
        ...data.changes[k],
      })) {
        const el = form.elements.namedItem(key);
        if (el.type === "checkbox") el.checked = v;
        else el.value = v;
      }
      switchTab(false);
      showStage(8);
      refresh();
    };
    $("#scores").append(tr);
  }
}
showStage(8);
refresh();
benchmarks().catch(
  () =>
    ($("#cases").textContent =
      "The benchmark file is unavailable. Run python -m scripts.benchmark and refresh."),
);
