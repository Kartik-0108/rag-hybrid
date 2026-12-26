"use strict";

(() => {
  const formats = {
    summary: ["book", "Summary", "A quick overview"],
    notes: ["notes", "Study notes", "Key takeaways"],
    quiz: ["quiz", "Quiz", "Multiple choice"],
    flashcards: ["deck", "Flashcards", "Active recall"]
  };
  const output = $("study-output"), status = $("study-status");
  let mode = "summary", scopeKey, pending;

  function reset() {
    pending?.abort();
    pending = null;
    studyAnswer = null;
    if (activeView === "study") closeSources();
    output.replaceChildren();
    status.textContent = "";
    $("generate").disabled = !activeDocs().length;
    const hint = element("div", undefined, "study-hint");
    const text = element("div");
    const available = activeDocs().length > 0;
    text.append(element("strong", available ? "Learn with your sources" : "Choose a document"),
      element("p", available ? "Generate " + ({
        summary:"an overview", notes:"a set of notes", quiz:"a practice quiz", flashcards:"a deck"
      })[mode] + " and open any numbered citation to check the original passage."
        : "Select a document in the library or upload a PDF or Markdown file."));
    hint.append(icon(available ? "sources" : "file"), text);
    output.append(hint);
  }

  function syncScope() {
    const docs = activeDocs();
    const key = JSON.stringify([emptyScope, [...selected], docs]);
    $("study-scope").querySelector("span").textContent = docs.length === 1
      ? docs[0].title : docs.length + " documents";
    if (key !== scopeKey) {
      scopeKey = key;
      reset();
    }
  }

  function selectFormat(value) {
    mode = value;
    for (const button of $("formats").children) {
      button.setAttribute("aria-pressed", String(button.dataset.format === mode));
    }
    $("quantity").hidden = $("study-count").disabled = ["summary","notes"].includes(mode);
    reset();
  }

  for (const [key, [symbol, title, desc]] of Object.entries(formats)) {
    const choice = action(symbol, "", () => selectFormat(key));
    choice.dataset.format = key;
    choice.append(element("strong", title), element("small", desc));
    $("formats").append(choice);
  }
  document.addEventListener("scope-change", syncScope);
  document.addEventListener("study-open", syncScope);
  $("study-scope").onclick = () => $("scope").click();
  selectFormat(mode);
  syncScope();

  function citations(root, ids) {
    for (const n of ids) {
      const chip = citationChip(studyAnswer, n);
      if (chip) root.append(" ", chip);
    }
  }

  function practice(root, data) {
    const isQuiz = mode === "quiz";
    const items = isQuiz ? data.quiz : data.flashcards;
    const responses = new Map();
    let index = 0;

    function draw() {
      if (activeView === "study") closeSources();
      const item = items[index];
      const top = element("div", undefined, "practice-head");
      const score = Array.from(responses).filter(([i, answer]) => items[i].answer_index === answer).length;
      const label = (isQuiz ? "Question " : "Card ") + (index + 1) + " of " + items.length;
      top.append(element("strong", label));
      if (isQuiz) {
        const state = element("span", responses.size ? score + " / " + responses.size + " correct" : "Not started", "score");
        state.setAttribute("role", "status");
        top.append(state);
      }
      const meter = document.createElement("progress");
      meter.max = items.length;
      meter.value = isQuiz ? responses.size : index + 1;
      meter.setAttribute("aria-label", isQuiz ? "Questions completed" : "Cards viewed");
      const body = element("div", undefined, "exercise");
      const prev = action("prev", "Previous", () => { index--; draw(); });
      const next = action("next", "Next", () => { index++; draw(); }, "primary");
      prev.disabled = !index;
      next.disabled = index === items.length - 1;
      const controls = element("div", undefined, "practice-actions");
      controls.append(prev);
      if (isQuiz) {
        body.append(element("h3", item.question));
        const answered = responses.has(index), picked = responses.get(index);
        const choices = element("div", undefined, "choices");
        item.options.forEach((text, i) => {
          const option = element("button");
          option.append(element("span", "ABCD"[i]), text);
          option.disabled = answered;
          if (answered && i === item.answer_index) {
            option.className = "right";
            option.append(icon("check"));
          } else if (i === picked) {
            option.className = "wrong";
            option.append(icon("close"));
          }
          option.onclick = () => {
            responses.set(index, i);
            draw();
            root.querySelector(".explanation").focus();
          };
          choices.append(option);
        });
        body.append(choices);
        next.disabled = !answered || next.disabled;
        if (answered) {
          const explanation = element("div", undefined, "explanation");
          explanation.tabIndex = -1;
          explanation.append(element("strong", picked === item.answer_index ? "Correct" :
            "Correct answer — " + item.options[item.answer_index]), item.explanation);
          citations(explanation, item.citation_ids);
          body.append(explanation);
        }
        if (responses.size === items.length && index === items.length - 1) {
          controls.append(action("refresh", "Try again", () => { responses.clear(); index = 0; draw(); }, "primary"));
        } else controls.append(next);
      } else {
        const flip = element("button", undefined, "flip-card");
        const front = element("div"), back = element("div");
        front.append(element("small", "Fill in the blank"), element("strong", item.front));
        back.append(element("small", "Answer"), element("strong", item.back));
        const hint = element("span", "Reveal answer");
        hint.prepend(icon("flip"));
        flip.append(front, back, hint);
        function turn(show) {
          front.hidden = show;
          back.hidden = !show;
          flip.setAttribute("aria-pressed", String(show));
          hint.replaceChildren(icon("flip"), show ? "Show question" : "Reveal answer");
        }
        turn(false);
        flip.onclick = () => turn(back.hidden);
        body.append(flip);
        const refs = element("div", "Source");
        citations(refs, item.citation_ids);
        controls.append(refs, next);
      }
      root.replaceChildren(top, meter, body, controls);
      if (activeView === "study") root.scrollIntoView({block:"nearest"});
    }
    draw();
  }

  function display(data) {
    if (data.abstained || !data.citation_valid || !data.citations.length) {
      output.replaceChildren(element("p",
        "There isn’t enough verified material for this topic. Try another focus or document.", "warning"));
      return;
    }
    studyAnswer = data;
    const card = element("section", undefined, "surface study-result");
    const heading = element("div", undefined, "meta");
    heading.append(icon(formats[mode][0]), formats[mode][1]);
    if (data.local_excerpt) heading.append(element("small", "Local excerpts"));
    heading.append(badge("Sources verified"));
    const content = element("div");
    card.append(heading, content);
    output.replaceChildren(card);
    if (data.content) {
      content.className = "reply";
      renderMarkdown(content, data.content, n => citationChip(data, n));
    } else {
      practice(content, data);
    }
    if (data.warnings.includes("local_excerpt_fallback")) {
      card.append(element("small", "The model response was unavailable or unsupported. Showing verified excerpts."));
    }
  }

  $("study-form").onsubmit = async event => {
    event.preventDefault();
    if (pending || !activeDocs().length) return;
    reset();
    const controller = pending = new AbortController();
    $("generate").disabled = true;
    output.replaceChildren();
    status.replaceChildren("Preparing " + formats[mode][1].toLowerCase() + "…",
      action("close", "Cancel", reset));
    try {
      const data = await request("/study/generate", {
        method:"POST", headers:{"Content-Type":"application/json"}, signal:controller.signal,
        body:JSON.stringify({mode, topic:$("focus-topic").value.trim() || null,
          count:$("study-count").disabled ? 5 : Number($("study-count").value),
          doc_ids:selected.size ? [...selected] : null})
      });
      if (pending !== controller) return;
      status.textContent = "";
      display(data);
      if (activeView === "study") output.scrollIntoView({block:"start"});
    } catch (err) {
      if (pending === controller) status.textContent = err.message;
    } finally {
      if (pending === controller) {
        pending = null;
        $("generate").disabled = false;
      }
    }
  };
})();
