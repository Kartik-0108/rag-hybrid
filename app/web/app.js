"use strict";

const $ = id => document.getElementById(id);
const box = $("question"), thread = $("thread"), scrollArea = $("scroll");
const selected = new Set();
let library = [], uploading = false, current = null, questionOffset = 0;
let conversationId = null, historyVersion = 0;
// The API distinguishes [] (match nothing) from null (the whole library).
let emptyScope = false;

function element(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", "#i-" + name);
  svg.append(use);
  return svg;
}

function action(name, text, run, cls = "") {
  const button = element("button", text, cls);
  button.type = "button";
  button.prepend(icon(name));
  button.onclick = run;
  return button;
}

async function fetchResponse(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    const failure = new Error(typeof error.detail === "string" ? error.detail : "Request failed (" + response.status + "). Please retry.");
    failure.status = response.status;
    throw failure;
  }
  return response;
}

async function request(url, options) {
  return (await fetchResponse(url, options)).json();
}

function theme(dark) {
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  $("theme").setAttribute("aria-pressed", String(dark));
  $("theme").title = dark ? "Switch to light mode" : "Switch to dark mode";
}
theme(document.documentElement.dataset.theme === "dark");
$("theme").onclick = () => {
  theme(document.documentElement.dataset.theme !== "dark");
  try { localStorage.setItem("folio.theme", document.documentElement.dataset.theme); } catch {}
};

// Each side pane can dock independently on wide screens.
const narrow = matchMedia("(max-width: 920px)");
const overlaySources = matchMedia("(max-width: 1199px)");
let sourceAnswer = null, studyAnswer = null, sourceChip = null;
let activeView = "chat";

function selectView(view) {
  if (view === activeView) return;
  closeSources();
  sourceChip = null;
  activeView = view;
  for (const tab of $("views").children) {
    if (tab.dataset.view === view) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
  scrollArea.hidden = document.querySelector(".bottom").hidden = view !== "chat";
  $("study").hidden = view !== "study";
  $("analytics").hidden = view !== "analytics";
  $("toggle-sources").hidden = view === "analytics";
  if (view === "analytics") document.dispatchEvent(new Event("analytics-open"));
  if (view === "study") document.dispatchEvent(new Event("study-open"));
}
for (const tab of $("views").children) tab.onclick = () => selectView(tab.dataset.view);
function syncPanels() {
  $("menu").hidden = !$("library").hidden;
  $("mini-new").hidden = !$("library").hidden;
  $("menu").setAttribute("aria-expanded", String(!$("library").hidden));
  $("toggle-sources").setAttribute("aria-expanded", String(!$("sources").hidden));
  const left = narrow.matches && !$("library").hidden;
  const right = overlaySources.matches && !$("sources").hidden;
  $("shade").hidden = !(left || right);
  document.querySelector("main").inert = left || right;
  $("library").inert = right;
}
function showLibrary(visible) {
  if (visible && overlaySources.matches) closeSources();
  $("library").hidden = !visible;
  syncPanels();
  $(visible ? "hide" : "menu").focus();
}
function closeSources() {
  $("sources").hidden = true;
  sourceChip?.classList.remove("active");
  syncPanels();
}
function dismiss() {
  if (!$("sources").hidden) {
    closeSources();
    (sourceChip?.isConnected ? sourceChip : $("toggle-sources")).focus({preventScroll:true});
  } else if (narrow.matches) showLibrary(false);
}
function layout() {
  if (overlaySources.matches) closeSources();
  $("library").hidden = narrow.matches;
  syncPanels();
}
layout();
narrow.onchange = overlaySources.onchange = layout;
$("dismiss").onclick = $("shade").onclick = dismiss;
$("hide").onclick = () => showLibrary(false);
$("menu").onclick = () => showLibrary(true);
$("scope").onclick = () => {
  showLibrary(true);
  ($("docs").querySelector("input:checked, input") || $("drop")).focus();
};
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && !$("compare").open) dismiss();
});

function pageLabel(c) {
  return c.page_start === c.page_end ? "Page " + c.page_start : "Pages " + c.page_start + "–" + c.page_end;
}
function badge(text) {
  const node = element("span", text, "badge");
  node.prepend(icon("check"));
  return node;
}
function showSources(data, number, chip) {
  if (narrow.matches) $("library").hidden = true;
  sourceChip?.classList.remove("active");
  sourceChip = chip;
  sourceChip?.classList.add("active");
  if (activeView === "chat") sourceAnswer = data;
  $("sources").hidden = false;
  syncPanels();
  $("cards").replaceChildren();
  let target;
  for (const c of data?.citations || []) {
    const card = element("section", undefined, "source");
    card.tabIndex = -1;
    const title = element("h3", c.doc_id);
    title.prepend(element("span", "[" + c.n + "]"));
    const quote = element("blockquote");
    quote.append(element("mark", c.quote));
    card.append(title, element("p", [c.section, pageLabel(c)].filter(Boolean).join(" · ")),
      data.citation_valid ? badge("Citation verified") : element("small", "Unverified"), quote);
    if (c.n === number) {
      card.classList.add("selected");
      target = card;
    }
    $("cards").append(card);
  }
  if (!data?.citations.length) {
    const empty = element("div", undefined, "empty");
    empty.append(icon("file"), element("h3", "No sources yet"),
      element("p", "Select a numbered citation in an answer to see its page and supporting passage."));
    $("cards").append(empty);
  }
  (target || $("dismiss")).focus({preventScroll:true});
  if (target) target.scrollIntoView({block:"nearest"});
}
$("toggle-sources").onclick = () => {
  if (!$("sources").hidden) return dismiss();
  showSources(activeView === "study" ? studyAnswer : sourceAnswer);
};

function citationChip(data, n) {
  if (!data.citations.some(c => c.n === n)) return null;
  const chip = element("button", "[" + n + "]", "chip");
  chip.type = "button";
  chip.setAttribute("aria-label", "Open source " + n);
  chip.onclick = () => showSources(data, n, chip);
  return chip;
}

// Document selection drives both the request scope and the suggested prompts.
function activeDocs() {
  if (emptyScope) return [];
  return library.filter(d => !selected.size || selected.has(d.doc_id));
}
function docButton(doc) {
  const row = action("file", "", () => {
    if (emptyScope || (selected.size && !selected.has(doc.doc_id))) return showLibrary(true);
    ask("Summarize the document", [doc]);
  }, "doc");
  row.title = "Summarize " + doc.title + " (" + doc.doc_id + ")";
  row.setAttribute("aria-label", row.title);
  const detail = element("span");
  detail.append(element("strong", doc.title),
    element("small", doc.chunk_count.toLocaleString() + (doc.chunk_count === 1 ? " chunk" : " chunks")));
  row.append(detail);
  return row;
}
function updateScope() {
  const all = !emptyScope && !selected.size;
  $("all-docs").checked = all;
  for (const row of $("docs").children) {
    const input = row.querySelector("input");
    if (!input) continue;
    input.checked = selected.has(input.value);
    row.querySelector("button").disabled = !all && !input.checked;
  }
  const docs = activeDocs();
  $("scope-label").textContent = all ? "All documents" :
    emptyScope ? "No documents selected" :
    docs.length !== selected.size ? "Selection unavailable" :
    docs.length === 1 ? docs[0].title : docs.length + " documents";
  $("scope").title = all ? "Change document selection" : docs.map(d => d.title).join(", ");
  questionOffset = 0;
  welcome(docs);
  document.dispatchEvent(new Event("scope-change"));
}
$("all-docs").onchange = () => setScope(null);
function scopeRow(doc) {
  const row = element("div", undefined, "scope-row");
  const input = element("input");
  input.type = "checkbox";
  input.value = doc.doc_id;
  input.setAttribute("aria-label", "Search " + doc.title + " (" + doc.doc_id + ")");
  input.onchange = () => {
    emptyScope = false;
    if (input.checked) selected.add(doc.doc_id);
    else selected.delete(doc.doc_id);
    updateScope();
  };
  const remove = action("trash", "", () => deleteDocument(doc, remove), "icon remove-doc");
  remove.title = "Delete document " + doc.title;
  remove.setAttribute("aria-label", remove.title);
  row.append(docButton(doc), input, remove);
  return row;
}

async function deleteDocument(doc, button) {
  if (!confirm("Delete “" + doc.title + "” (" + doc.doc_id + ")?\n\nThis removes the source file and its search index. Saved chats and quotes will remain.")) return;
  button.disabled = true;
  const status = $("status");
  status.textContent = "Removing document…";
  try {
    await request("/documents/" + encodeURIComponent(doc.doc_id), {method:"DELETE"});
    if (selected.delete(doc.doc_id) && !selected.size) emptyScope = true;
    library = library.filter(d => d.doc_id !== doc.doc_id);
    button.closest(".scope-row")?.remove();
    $("count").textContent = library.length;
    updateScope();
    status.textContent = "Document deleted.";
    await refresh();
  } catch (err) {
    button.disabled = false;
    status.textContent = err.message;
    if (err.status === 404) await refresh();
  }
}

function welcome(docs) {
  const quick = $("quick-actions");
  quick.replaceChildren();
  $("suggestions").hidden = !docs.length;
  if (!docs.length) {
    if (emptyScope || selected.size) {
      $("subtitle").textContent = "Choose an indexed document to continue.";
      quick.append(action("layers", "Choose documents", () => showLibrary(true)));
      return;
    }
    $("subtitle").textContent = "Upload a PDF or Markdown file to start exploring.";
    quick.append(action("upload", "Add a document", () => $("picker").click()));
    return;
  }
  $("subtitle").textContent = selected.size
    ? "Answers will use only " + (docs.length === 1 ? "your selected document." : "the " + docs.length + " selected documents.")
    : "Explore your library with answers and verifiable citations.";
  const topic = docs.length === 1 ? docs[0].title : "the selected documents";
  quick.append(action("spark", "Summarize", () => ask("Summarize the document")),
    action("idea", "Key concepts", () => ask("What are the key concepts in " + topic + "?")));
  if (docs.length > 1) quick.append(action("compare", "Compare docs", () => compare(docs)));

  const prompts = docs.map(doc => {
    if (doc.doc_id === "rfc9110") return ["What does the Content-Type header tell a recipient?",
      "Which unit does Content-Length use?", "What does Retry-After tell a user agent?"];
    if (doc.doc_id === "rfc9111") return ["How does HTTP caching improve performance?",
      "When is a cached response considered fresh?", "What is a shared cache?"];
    if (/AWS Certified Developer/i.test(doc.title)) return ["How does AWS Lambda handle asynchronous retries?",
      "How does DynamoDB use partition keys?", "How do I test Lambda functions locally?"];
    return ["Summarize " + doc.title, "What is the main purpose of " + doc.title + "?",
      "What examples does " + doc.title + " include?"];
  });
  const questions = [0,1,2].flatMap(i => prompts.map(group => group[i]));
  $("shuffle").hidden = questions.length < 4;
  $("shuffle").onclick = () => {
    questionOffset = (questionOffset + 3) % questions.length;
    showQuestions();
  };
  function showQuestions() {
    $("starters").replaceChildren();
    for (const text of questions.slice(questionOffset, questionOffset + 3)) {
      const btn = action("chat", text, () => ask(text));
      btn.append(icon("arrow"));
      $("starters").append(btn);
    }
  }
  showQuestions();
}

function compare(docs) {
  for (const id of ["first", "second"]) {
    $(id).replaceChildren(...docs.map(d => new Option(d.title, d.doc_id)));
  }
  $("second").selectedIndex = 1;
  $("pair").onchange = () => {
    $("pair").querySelector(".primary").disabled = $("first").value === $("second").value;
  };
  $("pair").onchange();
  $("pair").onsubmit = e => {
    e.preventDefault();
    const pair = [$("first"), $("second")].map(s => docs[s.selectedIndex]);
    $("compare").close();
    ask("Summarize the document", pair);
  };
  $("compare").showModal();
}
$("cancel-pair").onclick = () => $("compare").close();

async function refresh() {
  try {
    library = await request("/documents");
    $("count").textContent = library.length;
    $("docs").replaceChildren(...library.map(scopeRow));
    if (!library.length) $("docs").append(element("small", "No documents indexed yet."));
    updateScope();
    $("connection").textContent = "Connected";
    $("connection").className = "online";
  } catch {
    $("connection").textContent = "Disconnected";
    $("connection").className = "";
    $("status").textContent = "Could not load documents. Try refreshing.";
  }
}
$("refresh").onclick = refresh;
$("attach").onclick = () => $("picker").click();

async function upload(files) {
  if (uploading || !files.length) return;
  uploading = $("attach").disabled = $("drop").disabled = true;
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
    uploading = $("attach").disabled = $("drop").disabled = false;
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


function developerDetails(data, job, body) {
  const details = element("details");
  const summary = element("summary", "Developer details");
  summary.prepend(icon("dev"));
  summary.append(icon("down"));
  const list = element("dl");
  function field(key, value) {
    list.append(element("dt", key), element("dd", String(value)));
  }
  field("Mode", data.greeting ? "Greeting" : data.summary_title || data.document_choices?.length
    ? "Document highlights" : job.mode);
  field("Scope", body.summary_doc_id || (body.doc_ids ? body.doc_ids.join(", ") || "No documents" : "All documents"));
  if (data.rewritten_query) field("Rewritten query", data.rewritten_query);
  const timings = data.timings ?? data.timings_ms ?? {};
  for (const [name, ms] of Object.entries(typeof timings === "number" ? {total_ms: timings} : timings)) {
    if (typeof ms === "number") field(name.replace(/_ms$/, "").replaceAll("_", " "), ms.toFixed(1) + " ms");
  }
  if (data.citations.length) {
    field("Cited chunks", data.citations.map(c => "[" + c.n + "] " + c.chunk_id).join("\n"));
    if (data.answer_relevant != null) field("Answer relevant", data.answer_relevant ? "Yes" : "No");
  }
  field("Warnings", data.warnings.join(", ") || "None");
  field("Request ID", data.request_id);
  details.append(summary, list);
  return details;
}

function notice(data) {
  const banner = element("div", undefined, "warning");
  const help = {
    provider_timeout: "The answer service took too long to respond.",
    provider_connection_failed: "Folio couldn’t connect to the answer service.",
    provider_http_503: "The answer service is temporarily unavailable.",
    provider_http_429: "The provider’s request limit was reached.",
    provider_http_401: "Check the API key for your configured provider.",
    provider_http_403: "Check the API key and model permissions.",
    provider_http_404: "Check the configured model and provider URL.",
    generation_unavailable: "The answer service is unavailable. Please retry.",
    below_evidence_threshold: "Try a more specific topic or summarize a document.",
    off_topic_answer: "Try naming the topic or adding a detail from the document.",
    empty_context: "Check your document selection and try again.",
    insufficient_evidence: "Try a more specific question or check the document has readable text."
  };
  const message = [...data.warnings].reverse().map(key => help[key]).find(Boolean);
  banner.append(element("strong", data.abstained ? "Abstained" : "Related passage"),
    element("div", message || "I couldn’t verify an answer from the selected sources."));
  return banner;
}

async function copyAnswer(button, data) {
  const sources = data.citations.map(c => "[" + c.n + "] " + c.doc_id + " · " + pageLabel(c));
  try {
    await navigator.clipboard.writeText([data.answer, ...sources].join("\n"));
    button.replaceChildren(icon("check"), "Copied");
  } catch {
    button.textContent = "Select text to copy";
  }
  setTimeout(() => button.replaceChildren(icon("copy"), "Copy answer"), 1800);
}

function feedbackControls(data) {
  const group = element("div", undefined, "feedback");
  const status = element("small");
  status.setAttribute("role", "status");
  const messageId = data.message_id ?? data.id;
  const buttons = ["up", "down"].map(rating => {
    const button = action("vote", "", async () => {
      if (button.getAttribute("aria-pressed") === "true") return;
      for (const b of buttons) b.disabled = true;
      try {
        await request("/messages/" + messageId + "/feedback", {
          method:"POST", headers:{"Content-Type":"application/json"},
          body:JSON.stringify({rating, conversation_id:data.conversation_id})
        });
        for (const b of buttons) b.setAttribute("aria-pressed", String(b === button));
        status.textContent = "Saved";
        setTimeout(() => { status.textContent = ""; }, 1800);
      } catch {
        status.textContent = "Couldn’t save rating";
      } finally {
        for (const b of buttons) b.disabled = false;
      }
    }, "vote-" + rating);
    button.title = rating === "up" ? "Helpful" : "Not helpful";
    button.setAttribute("aria-label", button.title);
    button.setAttribute("aria-pressed", String(data.feedback?.rating === rating));
    return button;
  });
  group.append(status, ...buttons);
  return group;
}

function render(data, job, body) {
  const article = element("article", undefined, "answer");
  const meta = element("div", undefined, "meta");
  meta.append(icon("logo"), "Folio");
  if (data.local_excerpt) meta.append(element("small", data.summary_title ? "Highlights" : "Local excerpt"));
  if (data.citations.length && data.citation_valid && !data.abstained) {
    meta.append(badge("Sources verified"));
  }
  article.append(meta);
  if (data.summary_title) article.append(element("h2", data.summary_title));
  if (data.abstained || data.warnings.length) article.append(notice(data));
  if (!data.abstained) {
    const reply = element("div", undefined, "reply");
    const text = data.summary_title ? data.answer.split("\n").map(s => "- " + s).join("\n") : data.answer;
    renderMarkdown(reply, text, n => citationChip(data, n));
    article.append(reply);
  }
  if (data.document_choices?.length) {
    for (const doc of data.document_choices) article.append(docButton(doc));
  }
  const actions = element("div", undefined, "actions");
  if (data.citations.length) {
    sourceAnswer = data;
    actions.append(action("sources", data.citations.length === 1 ? "1 source" : data.citations.length + " sources",
      () => showSources(data, data.citations[0].n, article.querySelector(".chip"))));
  }
  const copy = action("copy", "Copy answer", () => copyAnswer(copy, data));
  actions.append(copy, action("refresh", "Retry", () => run(job)));
  if (data.message_id || data.id) actions.append(feedbackControls(data));
  article.append(actions, developerDetails(data, job, body));
  return article;
}

function resize() {
  box.style.height = "auto";
  box.style.height = box.scrollHeight + "px";
}

function busy(value) {
  $("stop").hidden = !value;
  $("send").hidden = value;
  box.readOnly = value;
  thread.setAttribute("aria-busy", String(value));
}

function ask(question, docs = []) {
  question = question.trim();
  if (!question || current) return;
  const bodies = (docs.length ? docs : [null]).map(doc => ({
    question, mode: $("mode").value, allow_excerpt:true, summary_doc_id:doc?.doc_id,
    doc_ids:emptyScope || selected.size ? [...selected] : null
  }));
  const label = !docs.length ? question : docs.length === 1 ? "Summarize " + docs[0].title :
    "Compare " + docs[0].title + " and " + docs[1].title;
  box.value = "";
  resize();
  run({label, bodies, mode:$("mode").selectedOptions[0].textContent});
}

const stageLabels = {
  rewriting:"Resolving your follow-up…", retrieving:"Searching documents…",
  reranking:"Ranking passages…", generating:"Generating…", verifying:"Checking citations…"
};

async function streamAnswer(body, signal, stage, draft) {
  const response = await fetchResponse("/query/stream", {
    method:"POST", headers:{"Content-Type":"application/json", Accept:"text/event-stream"},
    body:JSON.stringify({...body, conversation_id:conversationId || "new"}), signal
  });
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const {done, value} = await reader.read();
      if (done) throw new Error("The stream ended before the answer was confirmed.");
      buffer += decoder.decode(value, {stream:true});
      // Network chunks can split UTF-8 characters, CRLF pairs and event boundaries.
      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop();
      for (const frame of frames) {
        const lines = frame.split(/\r?\n/);
        const name = lines.find(line => line.startsWith("event:"))?.slice(6).trim();
        if (!name) continue; // SSE keep-alive
        const data = JSON.parse(lines.filter(line => line.startsWith("data:"))
          .map(line => line.slice(5).trimStart()).join("\n"));
        if (name === "error") throw new Error(data.message);
        if (name === "done") return data;
        if (name === "stage") {
          stage.textContent = stageLabels[data.stage] || "Working…";
          if (data.stage === "generating") draft.hidden = true;
        }
        if (name === "token") {
          if (draft.hidden) {
            draft.replaceChildren(element("small", "Draft · Not yet verified"));
            draft.hidden = false;
          }
          const follow = scrollArea.scrollHeight - scrollArea.scrollTop - scrollArea.clientHeight < 80;
          draft.append(data.text);
          if (follow) scrollArea.scrollTop = scrollArea.scrollHeight;
        }
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

async function run(job) {
  if (current) return;
  selectView("chat");
  setScope(job.bodies[0].doc_ids);
  closeSources();
  if (narrow.matches) showLibrary(false);
  const controller = current = new AbortController();
  $("intro").hidden = true;
  busy(true);
  const elapsed = element("span");
  const response = element("div", undefined, "answer draft");
  const pending = element("div", undefined, "pending");
  const stage = element("span", "Sending request…");
  stage.setAttribute("role", "status");
  const draft = element("div", undefined, "draft-text");
  draft.hidden = true;
  pending.append(icon("logo"), stage, elapsed);
  response.append(pending, draft);
  thread.append(element("article", job.label, "user"), response);
  scrollArea.scrollTop = scrollArea.scrollHeight;
  const start = performance.now();
  const tick = () => elapsed.textContent = ((performance.now() - start) / 1000).toFixed(1) + " s";
  tick();
  const timer = setInterval(tick, 100);
  try {
    const results = [];
    // Comparisons issue two summary requests. Wait for the first chat ID before the second.
    for (const body of job.bodies) {
      draft.hidden = true;
      const data = await streamAnswer(body, controller.signal, stage, draft);
      if (current !== controller || controller.signal.aborted) return;
      activate(data.conversation_id);
      results.push(data);
    }
    response.className = results.length > 1 ? "comparison" : "";
    response.replaceChildren(...results.map((data, i) => render(data, job, job.bodies[i])));
  } catch (err) {
    if (current !== controller) return;
    const stopped = controller.signal.aborted;
    controller.abort();
    response.className = "interrupted";
    response.replaceChildren(element("span", stopped ? "Request stopped" : err.message),
      action("refresh", "Retry", () => run(job)));
  } finally {
    clearInterval(timer);
    refreshHistory();
    if (current === controller) {
      current = null;
      busy(false);
      response.scrollIntoView({block:"nearest"});
      if (response.clientHeight > scrollArea.clientHeight) response.scrollIntoView({block:"start"});
      box.focus({preventScroll:true});
    }
  }
}

$("stop").onclick = () => current?.abort();
$("composer").onsubmit = e => { e.preventDefault(); ask(box.value); };
box.oninput = resize;
box.onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    ask(box.value);
  }
};
function resetThread() {
  selectView("chat");
  current?.abort();
  current = null;
  busy(false);
  closeSources();
  if (narrow.matches) showLibrary(false);
  sourceAnswer = sourceChip = null;
  $("cards").replaceChildren();
  thread.replaceChildren();
  $("intro").hidden = false;
  box.value = "";
  resize();
  box.focus();
}

function activate(id) {
  conversationId = id;
  try {
    if (id) sessionStorage.setItem("folio.chat", id);
    else sessionStorage.removeItem("folio.chat");
  } catch {}
  for (const button of $("chats").querySelectorAll("[data-id]")) {
    button.setAttribute("aria-current", String(button.dataset.id === id));
  }
}

function setScope(ids) {
  emptyScope = ids?.length === 0;
  selected.clear();
  for (const id of ids || []) selected.add(id);
  updateScope();
}

function newChat() {
  resetThread();
  activate(null);
  setScope(null);
  $("history-status").textContent = "";
}
$("new").onclick = $("mini-new").onclick = newChat;

async function openChat(id) {
  current?.abort();
  const control = current = new AbortController();
  busy(true);
  $("history-status").textContent = "Loading chat…";
  try {
    const chat = await request("/conversations/" + encodeURIComponent(id), {signal:control.signal});
    if (current !== control || control.signal.aborted) return;
    current = null;
    resetThread();
    activate(chat.id);
    setScope(chat.doc_ids);
    $("intro").hidden = true;
    for (let i = 0; i < chat.messages.length; i += 2) {
      const user = chat.messages[i], reply = chat.messages[i + 1];
      const body = {...user.metadata, question:user.content};
      const data = {...reply.metadata, ...reply, answer:reply.content, rewritten_query:user.rewritten_query};
      const label = body.summary_doc_id && data.summary_title ? "Summarize " + data.summary_title : user.content;
      const mode = Array.from($("mode").options).find(o => o.value === body.mode);
      const job = {label, bodies:[body], mode:mode?.textContent || body.mode};
      thread.append(element("article", label, "user"), render(data, job, body));
      if (mode) $("mode").value = mode.value;
    }
    scrollArea.scrollTop = scrollArea.scrollHeight;
    $("history-status").textContent = "";
  } catch (err) {
    if (current !== control) return;
    if (err.status === 404 && (!conversationId || conversationId === id)) newChat();
    $("history-status").textContent = control.signal.aborted && !err.status ? "" : err.message;
  } finally {
    if (current === control) {
      current = null;
      busy(false);
    }
  }
}

async function deleteChat(chat) {
  if (!confirm("Delete “" + chat.title + "” and all its messages?")) return;
  try {
    await request("/conversations/" + encodeURIComponent(chat.id), {method:"DELETE"});
  } catch (err) {
    if (err.status !== 404) {
      $("history-status").textContent = err.message;
      return;
    }
  }
  if (conversationId === chat.id) newChat();
  refreshHistory();
}

function chatRow(chat) {
  const row = element("div");
  const open = action("chat", "", () => openChat(chat.id));
  open.append(element("span", chat.title));
  open.title = chat.title;
  open.dataset.id = chat.id;
  open.setAttribute("aria-current", String(conversationId === chat.id));
  const remove = action("trash", "", () => deleteChat(chat), "icon");
  remove.title = "Delete " + chat.title;
  remove.setAttribute("aria-label", remove.title);
  row.append(open, remove);
  return row;
}

async function refreshHistory() {
  const version = ++historyVersion;
  try {
    const chats = await request("/conversations");
    if (version !== historyVersion) return;
    $("chats").replaceChildren(...chats.map(chatRow));
    if (!chats.length) $("chats").append(element("small", "Your chats will appear here."));
    $("chats").scrollTop = 0;
  } catch {
    if (version === historyVersion) $("history-status").textContent = "Could not load chats. Try refreshing.";
  }
}
$("reload-history").onclick = () => {
  $("history-status").textContent = "";
  refreshHistory();
};
refresh();
refreshHistory();
let savedId;
try { savedId = sessionStorage.getItem("folio.chat"); } catch {}
if (savedId) openChat(savedId);
