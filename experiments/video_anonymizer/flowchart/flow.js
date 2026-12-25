/* Flowcharts shared by ./models and the home page: arrows routed between the boxes, and the pop-ups. No dependencies. */
(function () {
  "use strict";
  var $ = function (s, el) { return (el || document).querySelector(s); };
  var $$ = function (s, el) { return Array.prototype.slice.call((el || document).querySelectorAll(s)); };
  if (!$("#pop")) return;

  /* ---------- arrows: routed from the boxes' real positions, so they follow any layout ----------
     data-wires: [{f, t, ff, tf, r: auto|lane-l|lane-r, nr (route when narrow), v (vertical first), lx, yb (element id),
     dy, x: "t", lab}] */
  var NS = "http://www.w3.org/2000/svg";
  function box(el, base) {
    var a = el.getBoundingClientRect();
    return { l: a.left - base.left, t: a.top - base.top, r: a.right - base.left, b: a.bottom - base.top,
             w: a.width, h: a.height, cx: a.left - base.left + a.width / 2, cy: a.top - base.top + a.height / 2 };
  }
  function auto(F, T, w, B) {
    var ff = w.ff == null ? 0.5 : w.ff, tf = w.tf == null ? 0.5 : w.tf, o0, o1, x, y, x0, x1, ym;
    if (!w.v && (T.l >= F.r - 1 || T.r <= F.l + 1)) {             // beside: horizontal, or h-v-h elbow
      var right = T.l >= F.r - 1, xa = right ? F.r : F.l, xb = right ? T.l : T.r;
      o0 = Math.max(F.t, T.t); o1 = Math.min(F.b, T.b);
      if (o1 - o0 > 10) { y = Math.min(Math.max(F.cy, o0 + 6), o1 - 6); return [[xa, y], [xb, y]]; }
      x = (xa + xb) / 2;
      return [[xa, F.cy], [x, F.cy], [x, T.cy], [xb, T.cy]];
    }
    var down = T.t >= F.b - 1;                                      // below / above: vertical, or v-h-v elbow
    x0 = w.x === "t" ? T.cx : F.l + ff * F.w;
    var ya = down ? F.b : F.t, yb = down ? T.t : T.b;
    if (x0 >= T.l + 6 && x0 <= T.r - 6) return [[x0, ya], [x0, yb]];
    x1 = T.l + tf * T.w;
    ym = w.yb && B[w.yb] ? B[w.yb].b + (w.dy || 0) : (ya + yb) / 2 + (w.dy || 0);
    return [[x0, ya], [x0, ym], [x1, ym], [x1, yb]];
  }
  function laneL(F, T, w) {
    var x = w.lx == null ? 6 : w.lx, x1 = T.l + (w.tf == null ? 0.3 : w.tf) * T.w;  // out of F's left side, down the margin
    return [[F.l, F.cy], [x, F.cy], [x, T.t - 6], [x1, T.t - 6], [x1, T.t]];
  }
  function laneR(F, T, w, W) {
    var x = Math.min(Math.max(F.r, T.r) + (w.lx == null ? 14 : w.lx), W - 3);
    return [[F.r, F.cy], [x, F.cy], [x, T.cy], [T.r, T.cy]];
  }
  function dropR(F, T, w, B) {
    var x0 = F.l + (w.ff == null ? 0.5 : w.ff) * F.w;
    var ym = w.yb && B[w.yb] ? B[w.yb].b + (w.dy || 0) : (F.b + T.t) / 2 + (w.dy || 0);
    var xr = T.r + (w.dx == null ? 18 : w.dx);
    return [[x0, F.b], [x0, ym], [xr, ym], [xr, T.cy], [T.r, T.cy]];
  }
  function draw(el) {
    var svg = $(":scope > svg.wires", el), labs = $(":scope > .wlabels", el);
    if (!svg) return;
    var base = el.getBoundingClientRect(), W = el.clientWidth, narrow = W < 760;
    var wires = JSON.parse(el.getAttribute("data-wires") || "[]");
    svg.setAttribute("viewBox", "0 0 " + W + " " + el.clientHeight);
    svg.innerHTML = '<defs><marker id="ah-' + (el.id || "w") + '" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" ' +
      'markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0 0 L10 5 L0 10 z"/></marker></defs>';
    labs.innerHTML = "";
    var B = {};
    wires.forEach(function (w) { if (w.yb) { var e = document.getElementById("m-" + w.yb); if (e) B[w.yb] = box(e, base); } });
    wires.forEach(function (w) {
      var fe = document.getElementById(w.f), te = document.getElementById(w.t);
      if (!fe || !te || !fe.offsetParent || !te.offsetParent) return;
      var F = box(fe, base), T = box(te, base), r = narrow && w.nr ? w.nr : (w.r || "auto");
      var pts = r === "lane-l" ? laneL(F, T, w) : r === "lane-r" ? laneR(F, T, w, W) : r === "drop-r" ? dropR(F, T, w, B) : auto(F, T, w, B);
      var d = "M " + pts.map(function (p) { return p[0].toFixed(1) + " " + p[1].toFixed(1); }).join(" L ");
      var path = document.createElementNS(NS, "path");
      path.setAttribute("d", d);
      path.setAttribute("marker-end", "url(#ah-" + (el.id || "w") + ")");
      svg.appendChild(path);
      if (w.lab) {                                                     // label on the longest segment
        var best = 0, bi = 0;
        for (var i = 0; i < pts.length - 1; i++) {
          var len = Math.abs(pts[i + 1][0] - pts[i][0]) + Math.abs(pts[i + 1][1] - pts[i][1]);
          if (len > best) { best = len; bi = i; }
        }
        var a = pts[bi], b = pts[bi + 1], s = document.createElement("span");
        s.className = "wl"; s.innerHTML = w.lab;
        if (Math.abs(a[1] - b[1]) < 1) { s.style.left = (a[0] + b[0]) / 2 + "px"; s.style.top = a[1] - 5 + "px"; s.style.transform = "translate(-50%, -100%)"; }
        else { s.style.left = a[0] + 7 + "px"; s.style.top = (a[1] + b[1]) / 2 + "px"; s.style.transform = "translateY(-50%)"; }
        labs.appendChild(s);
      }
    });
  }
  var flows = $$(".wired");
  function drawAll() { flows.forEach(draw); }
  var raf = 0;
  function soon() { cancelAnimationFrame(raf); raf = requestAnimationFrame(drawAll); }
  flows.forEach(function (f, i) { if (!f.id) f.id = "flow" + i; });
  if ("ResizeObserver" in window) flows.forEach(function (f) { new ResizeObserver(soon).observe(f); });
  window.addEventListener("resize", soon);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(soon);
  window.addEventListener("load", soon);
  soon();

  /* ---------- pop-ups: hover (or focus) shows a box's structure; click / tap pins it; Esc or outside closes ----------
     a hover pop-up lets the mouse through to the boxes under it; a pinned one can be scrolled and selected */
  var pop = $("#pop"), cur = null, pinned = false, hideT = 0;
  function kindOf(nd) { var m = /\bk-(\w+)/.exec(nd.className); return m ? m[1] : "data"; }
  function place(nd) {
    var r = nd.getBoundingClientRect(), pw = pop.offsetWidth, ph = pop.offsetHeight, vw = document.documentElement.clientWidth;
    var below = r.bottom + 10 + ph <= window.innerHeight || r.top - 10 - ph < 0;
    var top = below ? r.bottom + 10 : r.top - 10 - ph;
    var left = Math.min(Math.max(r.left, 12), vw - pw - 12);
    pop.style.top = top + window.scrollY + "px";
    pop.style.left = left + window.scrollX + "px";
  }
  function open(nd) {
    clearTimeout(hideT);
    if (cur === nd && !pop.hidden) return;
    if (cur) cur.classList.remove("on");
    var tpl = document.getElementById(nd.getAttribute("data-pop"));
    if (!tpl) return;
    pop.className = "pop k-" + kindOf(nd) + (pinned ? " pinned" : "");
    pop.innerHTML = "";
    pop.appendChild(tpl.content.cloneNode(true));
    var hint = document.createElement("p"); hint.className = "pop-pin";
    hint.textContent = "click the box to keep this open";
    if (matchMedia("(hover: hover)").matches) pop.insertBefore(hint, pop.children[1] || null);
    pop.hidden = false;
    cur = nd; nd.classList.add("on"); nd.setAttribute("aria-expanded", "true");
    place(nd);
  }
  function close() {
    pop.hidden = true; pinned = false; pop.classList.remove("pinned");
    if (cur) { cur.classList.remove("on"); cur.setAttribute("aria-expanded", "false"); }
    cur = null;
  }
  function later() { clearTimeout(hideT); if (!pinned) hideT = setTimeout(close, 180); }
  $$(".nd").forEach(function (nd) {
    nd.setAttribute("aria-expanded", "false");
    nd.addEventListener("mouseenter", function () { if (!pinned) open(nd); });
    nd.addEventListener("mouseleave", later);
    nd.addEventListener("focus", function () { if (!pinned) open(nd); });
    nd.addEventListener("blur", later);
    nd.addEventListener("click", function (e) {
      e.stopPropagation();
      if (cur === nd && pinned) { close(); return; }
      open(nd); pinned = true; pop.classList.add("pinned");
    });
  });
  pop.addEventListener("mouseenter", function () { clearTimeout(hideT); });
  pop.addEventListener("mouseleave", later);
  pop.addEventListener("click", function (e) { e.stopPropagation(); });
  document.addEventListener("click", function () { if (!pop.hidden) close(); });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape" && !pop.hidden) { var c = cur; close(); if (c) c.focus(); } });
  window.addEventListener("resize", function () { if (cur && !pop.hidden) place(cur); });
  window.addEventListener("scroll", function () { if (!pop.hidden && !pinned) close(); }, { passive: true });

})();
