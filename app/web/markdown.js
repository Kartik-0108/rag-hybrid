"use strict";

// Only fixed element names and text nodes. Never parse HTML, URLs or attributes
// from the answer. Literal code keeps its brackets, even when a citation exists.
function renderMarkdown(root, text, citation) {
  const lines = text.replace(/\r\n?/g, "\n").split("\n");
  const fence = /^\s*```(?:[\w+-]*)?\s*$/;
  const heading = /^ {0,3}(#{1,6})\s+(.+)/;
  const bullet = /^\s*(?:[-+*]|\d+[.)])\s+(.+)/;
  const cells = row => row.trim().replace(/^\||\|$/g, "").split("|").map(s => s.trim());
  function tableAt(i) {
    return lines[i].includes("|") && lines[i+1]?.includes("|") &&
      cells(lines[i+1]).every(cell => /^:?-{3,}:?$/.test(cell));
  }
  function inline(parent, line, bold = true) {
    const tokens = /(`[^`\n]+`|\*\*[^*\n]+\*\*|\[[1-9]\d{0,5}\])/g;
    let offset = 0;
    for (const match of line.matchAll(tokens)) {
      parent.append(line.slice(offset, match.index));
      const token = match[0];
      if (token.startsWith("`")) {
        parent.append(element("code", token.slice(1,-1)));
      } else if (bold && token.startsWith("**")) {
        const strong = element("strong");
        inline(strong, token.slice(2,-2), false);
        parent.append(strong);
      } else if (token.startsWith("[")) {
        parent.append(citation(Number(token.slice(1,-1))) || token);
      } else {
        parent.append(token);
      }
      offset = match.index + token.length;
    }
    parent.append(line.slice(offset));
  }

  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const title = line.match(heading);
    if (!line.trim()) {
      i++;
    } else if (fence.test(line)) {
      const start = ++i;
      while (i < lines.length && lines[i].trim() !== "```") i++;
      const pre = element("pre");
      pre.append(element("code", lines.slice(start, i).join("\n")));
      root.append(pre);
      i++;
    } else if (title) {
      const h = element("h" + Math.min(6, title[1].length + 1));
      inline(h, title[2]);
      root.append(h);
      i++;
    } else if (tableAt(i)) {
      const wrap = element("div", undefined, "table-scroll");
      const table = element("table");
      function row(text, section, tag) {
        const tr = element("tr");
        for (const value of cells(text)) {
          const cell = element(tag);
          inline(cell, value);
          tr.append(cell);
        }
        section.append(tr);
      }
      row(line, table.createTHead(), "th");
      i += 2;
      const body = table.createTBody();
      while (i < lines.length && lines[i].includes("|") && !fence.test(lines[i])) {
        row(lines[i++], body, "td");
      }
      wrap.append(table);
      root.append(wrap);
    } else if (bullet.test(line)) {
      const numbered = /^\s*\d/.test(line);
      const list = element(numbered ? "ol" : "ul");
      while (i < lines.length && bullet.test(lines[i]) && /^\s*\d/.test(lines[i]) === numbered) {
        const li = element("li");
        inline(li, lines[i++].match(bullet)[1]);
        list.append(li);
      }
      root.append(list);
    } else {
      const p = element("p");
      inline(p, line);
      root.append(p);
      i++;
    }
  }
}