(function () {
  "use strict";
  var btns = Array.prototype.slice.call(document.querySelectorAll(".tab-btn"));
  var panels = Array.prototype.slice.call(document.querySelectorAll(".tab-panel"));
  if (!btns.length) return;
  var KEY = "edgesense.dashboard.tab";

  function show(id, focusHash) {
    if (!panels.some(function (p) { return p.id === id; })) id = panels[0].id;
    panels.forEach(function (p) { p.hidden = p.id !== id; });
    btns.forEach(function (b) {
      var on = b.dataset.tab === id;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
      b.tabIndex = on ? 0 : -1;
    });
    try { localStorage.setItem(KEY, id); } catch (e) {}
    if (history.replaceState && !focusHash) history.replaceState(null, "", "#" + id);
    // Charts drawn while a tab was hidden have no size yet: ask them to refit.
    window.setTimeout(function () { window.dispatchEvent(new Event("resize")); }, 30);
  }

  btns.forEach(function (b, i) {
    b.addEventListener("click", function () { show(b.dataset.tab); window.scrollTo(0, 0); });
    b.addEventListener("keydown", function (e) {
      var j = e.key === "ArrowRight" ? i + 1 : e.key === "ArrowLeft" ? i - 1 : -1;
      if (j < 0) return;
      j = (j + btns.length) % btns.length;
      btns[j].focus(); show(btns[j].dataset.tab); e.preventDefault();
    });
  });

  // Start tab: URL hash (a tab id, or any section id inside a tab), else the last one used.
  var start = null, hash = location.hash.slice(1);
  if (hash) {
    var el = document.getElementById(hash);
    var p = el && (el.classList.contains("tab-panel") ? el : el.closest(".tab-panel"));
    if (p) start = p.id;
  }
  if (!start) { try { start = localStorage.getItem(KEY); } catch (e) {} }
  show(start || panels[0].id, !!hash);
  var target = hash && document.getElementById(hash);
  if (target && !target.classList.contains("tab-panel")) target.scrollIntoView();
})();
