"use strict";

(() => {
  const labels = {
    bm25:"BM25", dense:"Dense", hybrid:"Hybrid RRF", hybrid_rerank:"Hybrid + Rerank"
  };
  const percent = ratio => (ratio * 100).toLocaleString(undefined, {maximumFractionDigits:1}) + "%";
  const latency = ms => ms >= 1000 ? (ms / 1000).toFixed(2) + " s" : Math.round(ms) + " ms";

  function kpi(symbol, label, value, help) {
    const card = element("div", undefined, "surface kpi");
    card.title = help;
    const caption = element("span", label);
    caption.prepend(icon(symbol));
    card.append(caption, element("strong", value));
    return card;
  }

  function breakdown(data) {
    const modes = element("div", undefined, "surface modes");
    modes.append(element("h2", "Retrieval modes"), element("p", "Share of completed queries"));
    for (const [mode, label] of Object.entries(labels)) {
      const count = data.mode_breakdown[mode] || 0;
      const ratio = data.total_queries ? count / data.total_queries : 0;
      const row = element("div", undefined, "mode-bar");
      const track = element("div");
      const bar = element("div");
      bar.style.width = percentWidth(ratio);
      track.append(bar);
      row.append(element("span", label), track, element("strong", count.toLocaleString()),
        element("small", percent(ratio)));
      modes.append(row);
    }
    return modes;
  }

  function percentWidth(ratio) {
    return Math.min(100, Math.max(0, 100 * ratio)) + "%";
  }

  function feedback(data, votes) {
    const card = element("div", undefined, "surface votes");
    card.append(element("h2", "Answer feedback"),
      element("p", votes.toLocaleString() + (votes === 1 ? " rating" : " ratings")));
    const meter = element("div", undefined, "vote-meter");
    if (votes) {
      const up = element("div");
      up.style.width = percentWidth(data.feedback_up / votes);
      meter.append(up, element("div"));
    }
    card.append(meter);
    for (const [rating, label] of [["up","Helpful"], ["down","Not helpful"]]) {
      const row = element("div", label, "vote-" + rating);
      row.prepend(icon("vote"));
      row.append(element("strong", data["feedback_" + rating].toLocaleString()));
      card.append(row);
    }
    if (!votes) card.append(element("small", "Rate a chat answer to see feedback here."));
    return card;
  }

  function benchmarkTable(rows) {
    const card = element("div", undefined, "surface benchmarks");
    card.append(element("h2", "Retrieval benchmarks"));
    if (!rows.length) {
      card.append(element("p", "No evaluation reports yet. Run the retrieval benchmark to compare modes."));
      return card;
    }
    const first = rows[0];
    let label = "Latest evaluation report per mode";
    if (first.answerable_count != null && first.unanswerable_count != null &&
        rows.every(row => row.answerable_count === first.answerable_count &&
          row.unanswerable_count === first.unanswerable_count && row.chunk_count === first.chunk_count)) {
      label += " · " + (first.answerable_count + first.unanswerable_count) + " questions";
      if (first.chunk_count) label += " · " + first.chunk_count.toLocaleString() + " chunks";
    }
    card.append(element("p", label));
    const wrap = element("div", undefined, "table-scroll");
    const table = element("table");
    table.setAttribute("aria-label", "Page and quote retrieval benchmarks");
    const head = table.createTHead(), group = head.insertRow(), metrics = head.insertRow();
    const name = element("th", "Mode");
    name.rowSpan = 2;
    group.append(name);
    for (const label of ["Page", "Quote"]) {
      const th = element("th", label);
      th.colSpan = 3;
      group.append(th);
      for (const metric of ["Recall@5","Recall@10","MRR@10"]) metrics.append(element("th", metric));
    }
    const body = table.createTBody();
    for (const report of rows) {
      const row = body.insertRow();
      row.append(element("th", labels[report.retriever]));
      for (const group of ["page","quote"]) {
        for (const key of ["recall@5","recall@10","mrr@10"]) {
          const score = report[group][key];
          const best = score != null && rows.length > 1 && rows.every(r => r[group][key] <= score);
          row.append(element("td", score == null ? "—" : score.toFixed(3), best ? "best" : ""));
        }
      }
    }
    wrap.append(table);
    card.append(wrap);
    return card;
  }

  function display(data) {
    const votes = data.feedback_up + data.feedback_down;
    const kpis = element("div", undefined, "kpis");
    kpis.append(
      kpi("chat", "Total queries", data.total_queries.toLocaleString(), "Completed chat requests"),
      kpi("time", "p50 latency", data.total_queries ? latency(data.p50_ms) : "—", "Median response time"),
      kpi("time", "p95 latency", data.total_queries ? latency(data.p95_ms) : "—", "95th percentile response time"),
      kpi("sources", "Abstention rate", data.total_queries ? percent(data.abstention_rate) : "—", "Share of queries that abstained"),
      kpi("vote", "Helpful", votes ? percent(data.feedback_up / votes) : "—", "Share of ratings marked helpful")
    );
    const charts = element("div", undefined, "charts");
    charts.append(breakdown(data), feedback(data, votes));
    $("stats").replaceChildren(kpis, charts, benchmarkTable(data.benchmarks));
  }

  async function refreshStats() {
    const refresh = $("refresh-stats");
    if (refresh.disabled) return;
    refresh.disabled = true;
    $("stats-status").textContent = "Loading analytics…";
    try {
      display(await request("/analytics/summary", {cache:"no-store"}));
      $("stats-status").textContent = "";
    } catch (err) {
      $("stats-status").textContent = "Couldn’t refresh analytics. " + err.message;
    } finally {
      refresh.disabled = false;
    }
  }
  $("refresh-stats").onclick = refreshStats;
  document.addEventListener("analytics-open", refreshStats);
})();
