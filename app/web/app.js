"use strict";
const $ = id => document.getElementById(id);
const box = $("question"), thread = $("thread"), scrollArea = $("scroll");
let current = null, activeChip = null, uploading = false;

function element(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  svg.setAttribute("viewBox", name === "mark" ? "0 0 36 36" : "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", "#" + name);
  svg.append(use);
  return svg;
}
document.querySelectorAll("svg:not([width]):not([viewBox])").forEach(svg => {
  svg.setAttribute("viewBox", svg.closest(".brand") && !svg.closest("button") ? "0 0 36 36" : "0 0 24 24");
});

async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === "string" ? error.detail : "Request failed (" + response.status + "). Please retry.");
  }
  return response.json();
}

function starters(docs) {
  const rfc = docs.some(d => d.doc_id === "rfc9110");
  const questions = rfc ? [
    "What does Content-Type tell a recipient?",
    "Which unit does Content-Length use?",
    "What does Retry-After tell a user agent?"
  ] : docs.slice(0, 3).map(d => "What does " + d.title + " cover?");
  $("starters").replaceChildren();
  for (const question of questions) {
    const button = element("button", question);
    button.append(icon("arrow"));
    button.onclick = () => ask(question);
    $("starters").append(button);
  }
  if (!docs.length) {
    const button = element("button", "Add your first document");
    button.onclick = () => $("picker").click();
    $("starters").append(button);
  }
}

async function refresh() {
  try {
    const docs = await request("/documents");
    $("count").textContent = docs.length;
    $("docs").replaceChildren();
    for (const doc of docs) {
      const row = element("div", undefined, "doc");
      const detail = element("div", doc.title);
      row.title = doc.doc_id;
      detail.append(element("small", doc.chunk_count.toLocaleString() + (doc.chunk_count === 1 ? " chunk" : " chunks")));
      row.append(icon("file"), detail);
      $("docs").append(row);
    }
    if (!docs.length) $("docs").append(element("small", "No documents indexed yet."));
    starters(docs);
    $("connection").textContent = "Connected";
    document.querySelector(".dot").style.background = "";
  } catch (err) {
    $("connection").textContent = "Disconnected";
    document.querySelector(".dot").style.background = "#b04e28";
    $("docs").textContent = "Could not load documents. Try refreshing.";
  }
}
$("refresh").onclick = refresh;
refresh();

async function upload(files) {
  if (uploading || !files.length) return;
  uploading = $("drop").disabled = true;
  const status = $("status");
  const failures = [];
  try {
    for (const file of files) {
      status.textContent = "Indexing " + file.name + "…";
      try {
        if (!/\.(pdf|md)$/i.test(file.name) || !file.size || file.size > 25 * 1024 * 1024)
          throw new Error("Choose a nonempty PDF or .md up to 25 MiB.");
        const data = new FormData();
        data.append("file", file);
        await request("/upload", {method:"POST", body:data});
      } catch (err) { failures.push(file.name + " — " + err.message); }
    }
    await refresh();
    status.textContent = failures.join(" ") || "Indexed and ready to search.";
  } finally {
    uploading = $("drop").disabled = false;
  }
}
$("drop").onclick = () => $("picker").click();
$("picker").onchange = e => {
  upload(Array.from(e.target.files));
  e.target.value = "";
};
for (const event of ["dragover", "drop"]) window.addEventListener(event, e => e.preventDefault());
$("drop").ondragover = () => $("drop").classList.add("over");
$("drop").ondragleave = () => $("drop").classList.remove("over");
$("drop").ondrop = e => {
  $("drop").classList.remove("over");
  upload(Array.from(e.dataTransfer.files));
};

function closePanels() {
  $("sources").hidden = $("shade").hidden = true;
  $("library").classList.remove("open");
  activeChip?.classList.remove("active");
  activeChip?.focus({preventScroll:true});
  activeChip = null;
}
$("dismiss").onclick = $("hide").onclick = $("shade").onclick = closePanels;
$("menu").onclick = () => {
  closePanels();
  $("library").classList.add("open");
  $("shade").hidden = false;
  $("hide").focus();
};
document.addEventListener("keydown", e => { if (e.key === "Escape") closePanels(); });

function showSource(result, number, chip) {
  activeChip?.classList.remove("active");
  activeChip = chip;
  chip.classList.add("active");
  $("sources").hidden = false;
  $("cards").replaceChildren();
  let selected;
  for (const c of result.citations) {
    const card = element("section", undefined, "card");
    card.tabIndex = -1;
    const page = c.page_start === c.page_end ? "Page " + c.page_start : "Pages " + c.page_start + "–" + c.page_end;
    card.append(element("strong", "[" + c.n + "] " + c.doc_id),
      element("p", c.section + " · " + page),
      element("span", result.citation_valid ? "✓ Citation verified" : "Unverified", "tag"),
      element("p", c.quote));
    $("cards").append(card);
    if (c.n === number) selected = card;
  }
  selected.focus();
  selected.scrollIntoView({block:"nearest"});
}

function render(article, data, mode) {
  const meta = element("div", undefined, "meta");
  meta.append(icon("mark"), "Folio", element("small", mode),
    element("small", Math.round(data.timings?.total_ms ?? data.timings_ms) + " ms"));
  if (data.local_excerpt) meta.append(element("small", "Local excerpt"));
  article.replaceChildren(meta);
  if (data.abstained || data.warnings?.length) {
    const banner = element("div", undefined, "warning");
    banner.append(element("strong", data.abstained ? "Abstained" : "Warning"),
      " · " + (data.warnings || []).join(", "));
    article.append(banner);
  }
  const reply = element("div", undefined, "reply");
  for (const piece of data.answer.split(/(\[\d+\])/)) {
    const n = Number(piece.slice(1, -1));
    if (!/^\[\d+\]$/.test(piece) || !data.citations.some(c => c.n === n)) {
      reply.append(piece);
      continue;
    }
    const chip = element("button", piece, "chip");
    chip.setAttribute("aria-label", "Open source " + n);
    chip.onclick = () => showSource(data, n, chip);
    reply.append(chip);
  }
  article.append(reply);
}

function resize() {
  box.style.height = "auto";
  box.style.height = box.scrollHeight + "px";
}
function busy(value) {
  $("send").disabled = value;
  box.readOnly = value;
}
async function ask(question) {
  question = question.trim();
  if (!question || current) return;
  closePanels();
  const controller = current = new AbortController();
  const mode = $("mode").selectedOptions[0];
  $("intro").hidden = true;
  box.value = "";
  resize();
  busy(true);
  const response = element("article", "Searching documents…");
  thread.append(element("article", question, "user"), response);
  scrollArea.scrollTop = scrollArea.scrollHeight;
  try {
    const result = await request("/query", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({question, mode:mode.value, allow_excerpt:true}),
      signal:controller.signal
    });
    render(response, result, mode.textContent);
  } catch (err) {
    if (controller.signal.aborted) return;
    const retry = element("button", "Retry");
    retry.onclick = () => ask(question);
    response.replaceChildren(element("div", err.message, "warning"), retry);
  } finally {
    if (controller === current) {
      current = null;
      busy(false);
      scrollArea.scrollTop = scrollArea.scrollHeight;
      box.focus({preventScroll:true});
    }
  }
}
$("composer").onsubmit = e => { e.preventDefault(); ask(box.value); };
box.oninput = resize;
box.onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    ask(box.value);
  }
};
$("new").onclick = () => {
  current?.abort();
  current = null;
  busy(false);
  closePanels();
  thread.replaceChildren();
  $("intro").hidden = false;
  box.value = "";
  resize();
  box.focus();
};
