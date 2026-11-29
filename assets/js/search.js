/* Site-wide keyword search for /search/.
   Reads the embedded #search-index JSON, ranks posts with AND semantics across
   title / summary / category / tags / full text (English + Chinese), and
   renders highlighted snippets. No dependencies. */
(function () {
  "use strict";

  var rootEl = document.getElementById("search-index");
  var inputEl = document.getElementById("search-input");
  var resultsEl = document.getElementById("search-results");
  var statusEl = document.getElementById("search-status");
  var emptyEl = document.getElementById("search-empty");
  var chipsEl = document.getElementById("search-chips");
  if (!rootEl || !inputEl || !resultsEl) { return; }

  var docs;
  try {
    docs = JSON.parse(rootEl.textContent);
  } catch (err) {
    return;
  }

  var MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  var MAX_RESULTS = 40;
  var SNIPPET_BEFORE = 70;   /* characters of context before the first match */
  var SNIPPET_AFTER = 130;   /* characters of context after it */
  var CJK_RE = /[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]/;

  /* ---------- small helpers ---------- */

  function lower(s) { return (s || "").toLowerCase(); }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function formatDate(iso) {
    var m = /^(\d{4})-(\d{2})-(\d{2})/.exec(iso || "");
    if (!m) { return iso || ""; }
    return MONTHS[Number(m[2]) - 1] + " " + Number(m[3]) + ", " + m[1];
  }

  function capitalize(s) {
    return (s || "").charAt(0).toUpperCase() + (s || "").slice(1);
  }

  function countOccurrences(text, term) {
    var n = 0;
    var i = text.indexOf(term);
    while (i !== -1) {
      n += 1;
      i = text.indexOf(term, i + Math.max(term.length, 1));
    }
    return n;
  }

  /* ---------- index ---------- */

  docs = docs.filter(function (d) { return d && d.url; }).map(function (d) {
    return {
      url: d.url,
      zhUrl: d.zhUrl || "",
      zhTitle: d.zhTitle || "",
      title: d.title || "",
      date: d.date || "",
      category: d.category || "",
      tags: d.tags || [],
      desc: d.desc || "",
      text: d.text || "",
      zhText: d.zhText || "",
      nTitle: lower(d.title),
      nZhTitle: lower(d.zhTitle),
      nDesc: lower(d.desc),
      nCat: lower(d.category),
      nTags: (d.tags || []).map(lower),
      nText: lower(d.text),
      nZhText: lower(d.zhText)
    };
  });

  /* ---------- matching ---------- */

  function scoreDoc(d, terms) {
    var total = 0;
    var matched = 0;
    for (var i = 0; i < terms.length; i++) {
      var t = terms[i];
      var s = 0;
      var found = false;
      var c = countOccurrences(d.nTitle, t);
      if (c) { s += Math.min(c, 2) * 12; found = true; }
      c = countOccurrences(d.nZhTitle, t);
      if (c) { s += Math.min(c, 2) * 12; found = true; }
      c = countOccurrences(d.nDesc, t);
      if (c) { s += Math.min(c, 2) * 4; found = true; }
      if (countOccurrences(d.nCat, t)) { s += 2; found = true; }
      for (var g = 0; g < d.nTags.length; g++) {
        if (countOccurrences(d.nTags[g], t)) { s += 2; found = true; }
      }
      c = countOccurrences(d.nText, t);
      if (c) { s += Math.min(c, 8); found = true; }
      c = countOccurrences(d.nZhText, t);
      if (c) { s += Math.min(c, 8); found = true; }
      if (found) { matched += 1; total += s; }
    }
    return matched === terms.length ? total : 0;
  }

  function firstPos(text, terms) {
    var best = -1;
    for (var k = 0; k < terms.length; k++) {
      var p = text.indexOf(terms[k]);
      if (p !== -1 && (best === -1 || p < best)) { best = p; }
    }
    return best;
  }

  /* ---------- snippets & highlighting ---------- */

  function highlight(raw, terms) {
    var lowerRaw = lower(raw);
    var ranges = [];
    for (var k = 0; k < terms.length; k++) {
      var t = terms[k];
      if (!t) { continue; }
      var i = lowerRaw.indexOf(t);
      while (i !== -1 && ranges.length < 80) {
        ranges.push([i, i + t.length]);
        i = lowerRaw.indexOf(t, i + Math.max(t.length, 1));
      }
    }
    if (!ranges.length) { return escapeHtml(raw); }
    ranges.sort(function (a, b) { return a[0] - b[0] || a[1] - b[1]; });
    var merged = [];
    for (var r = 0; r < ranges.length; r++) {
      var last = merged[merged.length - 1];
      if (last && ranges[r][0] <= last[1]) {
        if (ranges[r][1] > last[1]) { last[1] = ranges[r][1]; }
      } else {
        merged.push(ranges[r].slice());
      }
    }
    var out = "";
    var prev = 0;
    for (var m = 0; m < merged.length; m++) {
      out += escapeHtml(raw.slice(prev, merged[m][0]));
      out += "<mark>" + escapeHtml(raw.slice(merged[m][0], merged[m][1])) + "</mark>";
      prev = merged[m][1];
    }
    out += escapeHtml(raw.slice(prev));
    return out;
  }

  function makeSnippet(d, terms) {
    /* Prefer the body whose language matches the query script. */
    var cjk = CJK_RE.test(terms.join(" "));
    var primary = cjk ? d.nZhText : d.nText;
    var primaryRaw = cjk ? d.zhText : d.text;
    var fallback = cjk ? d.nText : d.nZhText;
    var fallbackRaw = cjk ? d.text : d.zhText;
    var pos = firstPos(primary, terms);
    var text = primaryRaw;
    if (pos === -1) {
      pos = firstPos(fallback, terms);
      text = fallbackRaw;
    }
    if (pos === -1) {
      /* Every term matched only the metadata — fall back to the description. */
      return highlight(d.desc.slice(0, 240), terms);
    }
    var start = Math.max(0, pos - SNIPPET_BEFORE);
    var end = Math.min(text.length, pos + SNIPPET_AFTER);
    if (start > 0) {
      var sp = text.lastIndexOf(" ", start + 30);
      if (sp !== -1 && sp > start - 30) { start = sp + 1; }
    }
    if (end < text.length) {
      var ep = text.indexOf(" ", end - 30);
      if (ep !== -1 && ep < end + 60) { end = ep; }
    }
    var raw = text.slice(start, end);
    raw = (start > 0 ? "…" : "") + raw + (end < text.length ? "…" : "");
    return highlight(raw, terms);
  }

  /* ---------- rendering ---------- */

  function itemHtml(d, terms, showZhTitle) {
    var meta = [];
    meta.push('<time class="post-date" datetime="' + escapeHtml(d.date) + '">' + formatDate(d.date) + "</time>");
    if (d.category) { meta.push('<span class="post-cat">' + escapeHtml(capitalize(d.category)) + "</span>"); }
    if (d.zhUrl) { meta.push('<a class="search-zh" href="' + escapeHtml(d.zhUrl) + '">中文</a>'); }
    var html =
      '<li class="post-item search-item">' +
      '<div class="post-entry-meta">' + meta.join("") + "</div>" +
      '<a class="post-link" href="' + escapeHtml(d.url) + '">' + highlight(d.title, terms) + "</a>";
    if (showZhTitle && d.zhTitle) {
      html += '<p class="post-excerpt search-zh-title">' + highlight(d.zhTitle, terms) + "</p>";
    }
    html += '<p class="post-excerpt search-snippet">' + makeSnippet(d, terms) + "</p></li>";
    return html;
  }

  /* ---------- search lifecycle ---------- */

  var timer = null;
  var query = "";

  function syncUrl() {
    var url = new URL(location.href);
    if (query) { url.searchParams.set("q", query); }
    else { url.searchParams.delete("q"); }
    history.replaceState(null, "", url);
  }

  function showEmpty() {
    resultsEl.hidden = true;
    statusEl.textContent = "";
    emptyEl.hidden = false;
  }

  function run() {
    query = inputEl.value.trim();
    var terms = query.toLowerCase().split(/\s+/).filter(Boolean);
    if (!query) {
      showEmpty();
      syncUrl();
      return;
    }
    var scored = [];
    for (var i = 0; i < docs.length; i++) {
      var s = scoreDoc(docs[i], terms);
      if (s > 0) { scored.push({ d: docs[i], s: s }); }
    }
    scored.sort(function (a, b) {
      if (b.s !== a.s) { return b.s - a.s; }
      return (b.d.date || "").localeCompare(a.d.date || "");
    });
    var top = scored.slice(0, MAX_RESULTS);
    resultsEl.innerHTML = top.map(function (r) { return itemHtml(r.d, terms, CJK_RE.test(query)); }).join("");
    resultsEl.hidden = top.length === 0;
    emptyEl.hidden = true;
    if (top.length === 0) {
      statusEl.textContent = "No results for \u201C" + query + "\u201D.";
    } else {
      var msg = top.length + (top.length === 1 ? " result" : " results");
      if (scored.length > top.length) { msg += " \u00B7 showing the top " + top.length + " of " + scored.length; }
      statusEl.textContent = msg;
    }
    syncUrl();
  }

  /* ---------- wiring ---------- */

  function buildChips() {
    var counts = {};
    var labels = {};
    docs.forEach(function (d) {
      (d.tags || []).forEach(function (t) {
        var key = lower(t);
        counts[key] = (counts[key] || 0) + 1;
        labels[key] = t;
      });
    });
    Object.keys(counts)
      .sort(function (a, b) { return counts[b] - counts[a] || a.localeCompare(b); })
      .slice(0, 14)
      .forEach(function (key) {
        var li = document.createElement("li");
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "search-chip";
        btn.textContent = labels[key];
        btn.addEventListener("click", function () {
          inputEl.value = labels[key];
          inputEl.focus();
          run();
        });
        li.appendChild(btn);
        chipsEl.appendChild(li);
      });
  }

  var form = inputEl.form;
  if (form) { form.addEventListener("submit", function (e) { e.preventDefault(); run(); }); }

  inputEl.addEventListener("input", function () {
    clearTimeout(timer);
    timer = setTimeout(run, 120);
  });

  inputEl.addEventListener("keydown", function (e) {
    if (e.key === "Escape") {
      if (inputEl.value) {
        inputEl.value = "";
        run();
      } else {
        inputEl.blur();
      }
    }
  });

  document.addEventListener("keydown", function (e) {
    if (e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey) { return; }
    var t = e.target;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable)) { return; }
    e.preventDefault();
    inputEl.focus();
    inputEl.select();
  });

  buildChips();

  var initial = new URL(location.href).searchParams.get("q") || "";
  if (initial) {
    inputEl.value = initial;
    run();
  } else {
    showEmpty();
  }

  if (window.matchMedia && window.matchMedia("(min-width: 640px)").matches) {
    inputEl.focus();
  }
})();
