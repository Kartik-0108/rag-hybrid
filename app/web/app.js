"use strict";
const $ = id => document.getElementById(id);
const box = $("question"), thread = $("thread"), scrollArea = $("scroll");
let current = null, activeChip = null, uploading = false;
let library = [];
const selected = new Set();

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

function documentButton(doc, cls) {
  const row = element("button", undefined, cls);
  row.title = "Summarize " + doc.title + " (" + doc.doc_id + ")";
  row.setAttribute("aria-label", row.title);
  const detail = element("span", doc.title);
  detail.append(element("small", doc.chunk_count.toLocaleString() +
    (doc.chunk_count === 1 ? " chunk" : " chunks") + "  ·  Summarize"));
  row.append(icon("file"), detail, icon("arrow"));
  row.onclick = () => {
    if (selected.size && !selected.has(doc.doc_id)) {
      $("scope-info").textContent = "Select this document in the library first.";
      return;
    }
    ask("Summarize the document", doc);
  };
  return row;
}

function updateScope() {
  const all = !selected.size;
  $("all-docs").checked = all;
  $("all-docs").disabled = all;
  const active = library.filter(doc => all || selected.has(doc.doc_id));
  for (const row of $("docs").querySelectorAll(".scope-row")) {
    const input = row.querySelector("input");
    input.checked = selected.has(input.value);
    row.querySelector("button").disabled = !all && !input.checked;
  }
  $("scope-info").hidden = all;
  $("scope-info").textContent = active.length === 1
    ? "Searching only " + active[0].title
    : "Searching " + active.length + " selected documents";
  starters(active);
}

$("all-docs").onchange = () => {
  selected.clear();
  updateScope();
};

function scopeRow(doc) {
  const row = element("div", undefined, "scope-row");
  const input = element("input");
  input.type = "checkbox";
  input.value = doc.doc_id;
  input.setAttribute("aria-label", "Search " + doc.title + " (" + doc.doc_id + ")");
  input.onchange = () => {
    if (input.checked) selected.add(doc.doc_id);
    else selected.delete(doc.doc_id);
    updateScope();
  };
  row.append(input, documentButton(doc, "doc"));
  return row;
}

function starters(docs) {
  $("starters").replaceChildren();
  const actions = [
    ["file", "Summarize", "Get key points from a document", () => ask("Summarize the document")],
    ["chat", "Ask a question", "Find a detail in your library", () => box.focus()],
    ["upload", "Add a document", "Upload a PDF or Markdown file", () => $("picker").click()]
  ];
  if (docs.some(d => d.doc_id === "rfc9110")) {
    actions[1] = ["chat", "Ask a question", "Which unit does Content-Length use?",
      () => ask("Which unit does Content-Length use?")];
  }
  for (const [name, title, label, action] of docs.length ? actions : actions.slice(-1)) {
    const button = element("button");
    button.append(icon(name), icon("arrow"), element("strong", title), element("span", label));
    button.onclick = action;
    $("starters").append(button);
  }
}

async function refresh() {
  try {
    const docs = await request("/documents");
    library = docs;
    for (const id of selected) {
      if (!docs.some(doc => doc.doc_id === id)) selected.delete(id);
    }
    $("count").textContent = docs.length;
    $("docs").replaceChildren();
    for (const doc of docs) {
      $("docs").append(scopeRow(doc));
    }
    if (!docs.length) $("docs").append(element("small", "No documents indexed yet."));
    updateScope();
    $("connection").textContent = "Connected";
    document.querySelector(".dot").style.background = "";
  } catch (err) {
    $("connection").textContent = "Disconnected";
    document.querySelector(".dot").style.background = "#b04e28";
    $("docs").textContent = "Could not load documents. Try refreshing.";
  }
}
$("refresh").onclick = refresh;
$("drop").querySelector("svg").id = "upload";
document.querySelector("header > svg").id = "chat";
const quick = element("button", "Summarize", "quick");
quick.type = "button";
quick.prepend(icon("file"));
quick.onclick = () => ask("Summarize the document");
$("composer").prepend(quick);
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
  const ms = data.timings.total_ms;
  meta.append(icon("mark"), "Folio");
  if (!data.greeting && !data.document_choices?.length) {
    meta.append(element("small", data.summary_title ? "Document highlights" : mode),
      element("small", ms < 1000 ? Math.round(ms) + " ms" : (ms / 1000).toFixed(1) + " s"));
    if (data.local_excerpt && !data.summary_title) meta.append(element("small", "Local excerpt"));
  }
  article.replaceChildren(meta);
  if (data.summary_title) article.append(element("h2", data.summary_title));
  if (data.abstained || data.warnings?.length) {
    const banner = element("div", undefined, "warning");
    const help = {
      provider_timeout: "The answer service took too long to respond.",
      provider_connection_failed: "Folio couldn’t connect to the answer service.",
      provider_http_503: "The answer service is temporarily unavailable.",
      provider_http_429: "The provider’s request limit was reached.",
      provider_http_401: "Check the API key for your configured provider.",
      provider_http_403: "Check the API key and model permissions.",
      provider_http_404: "Check the configured model and provider URL.",
      generation_unavailable: "The answer service is unavailable. Try again in a moment.",
      below_evidence_threshold: "Try a specific topic or use Summarize to explore a document.",
      off_topic_answer: "Try naming the topic or adding a detail from the document.",
      insufficient_evidence: "Try a more specific question or check the document has readable text."
    };
    const reason = data.warnings.find(code => code.startsWith("provider_"));
    const fallback = data.local_excerpt && !data.abstained;
    const message = help[reason] || help[data.warnings[0]] ||
      "I couldn’t verify the sources. Try rephrasing your question.";
    banner.append(element("strong", fallback ? "Related passage from your document" : "No verified answer"),
      element("div", message + (fallback ? " Showing a verified excerpt instead." : "")));
    const details = element("details");
    details.append(element("summary", "Technical details"), data.warnings.join(", "));
    banner.append(details);
    article.append(banner);
    if (data.abstained) return;
  }
  const reply = element("div", undefined, "reply");
  const highlights = data.summary_title ? element("ul") : null;
  if (highlights) reply.append(highlights);
  for (const line of highlights ? data.answer.split("\n") : [data.answer]) {
    const target = highlights ? element("li") : reply;
    if (highlights) highlights.append(target);
    appendCitations(target, line, data);
  }
  article.append(reply);
  appendActions(article, data);
}

function appendCitations(reply, line, data) {
  for (const piece of line.split(/(\[\d+\])/)) {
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
}

function appendActions(article, data) {
  if (data.document_choices?.length) {
    for (const doc of data.document_choices) article.append(documentButton(doc, "choice"));
    return;
  }
  if (data.citations.length) {
    const actions = element("div", undefined, "actions");
    const sources = element("button", data.citations.length + (data.citations.length === 1 ? " source" : " sources"));
    sources.prepend(icon("file"));
    sources.onclick = () => article.querySelector(".chip").click();
    const copy = element("button", "Copy answer");
    copy.onclick = async () => {
      try {
        await navigator.clipboard.writeText(data.answer + "\n\n" + data.citations.map(c =>
          "[" + c.n + "] " + c.doc_id + ", p. " + c.page_start +
          (c.page_end === c.page_start ? "" : "–" + c.page_end)).join("\n"));
        copy.textContent = "Copied";
      } catch { copy.textContent = "Select text to copy"; }
      setTimeout(() => copy.textContent = "Copy answer", 2000);
    };
    actions.append(sources, copy);
    article.append(actions);
  }
}

function resize() {
  box.style.height = "auto";
  box.style.height = box.scrollHeight + "px";
}
function busy(value) {
  $("send").disabled = value;
  quick.disabled = value;
  box.readOnly = value;
}
async function ask(question, doc) {
  question = question.trim();
  if (!question || current) return;
  closePanels();
  const controller = current = new AbortController();
  const mode = $("mode").selectedOptions[0];
  $("intro").hidden = true;
  box.value = "";
  resize();
  busy(true);
  const response = element("article", doc ? "Finding key passages…" : "Checking your library…");
  response.className = "pending";
  thread.append(element("article", doc ? "Summarize " + doc.title : question, "user"), response);
  scrollArea.scrollTop = scrollArea.scrollHeight;
  try {
    const result = await request("/query", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({question, mode:mode.value, allow_excerpt:true, summary_doc_id:doc?.doc_id,
        doc_ids:selected.size ? [...selected] : null}),
      signal:controller.signal
    });
    render(response, result, mode.textContent);
  } catch (err) {
    if (controller.signal.aborted) return;
    const retry = element("button", "Retry");
    retry.onclick = () => ask(question, doc);
    response.replaceChildren(element("div", err.message, "warning"), retry);
  } finally {
    if (controller === current) {
      current = null;
      response.className = "";
      busy(false);
      response.scrollIntoView({block:"start"});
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
