/* HourGlass demo page.
 *
 * Every page: starting one player pauses the others that are playing. A paused
 * element is left alone: in Safari, pause() on an element that has never loaded
 * starts its media resource selection, and doing that for the page's ~600
 * elements froze the page for about two minutes (measured).
 * Preview page only (it has the keep checkboxes): the ticks are kept in this
 * browser's localStorage and exported as JSON, one list of row ids per tab in
 * page order. Storage can be unavailable (private window, blocked site data);
 * the page then still works, the ticks just do not survive a reload.
 */
(function () {
  "use strict";

  // With scripting enabled the native controls in <noscript> are inert. Once merged-player.js
  // has run, restore only the players it could not build (including pages where it failed to load).
  document.addEventListener("DOMContentLoaded", function () {
    var slots = document.getElementsByTagName("noscript");
    for (var i = 0; i < slots.length; i++) {
      var slot = slots[i];
      var src = slot.getAttribute("data-src");
      if (src && !slot.mergedPlayer) {
        var label = slot.parentNode.querySelector(".player-label");
        var media = document.createElement("audio");
        media.controls = true;
        media.preload = "none";
        media.setAttribute("aria-label", label ? label.textContent.trim() : "Input audio");
        media.setAttribute("src", src);
        slot.parentNode.insertBefore(media, slot);
      }
    }
  }, true);

  document.addEventListener(
    "play",
    function (event) {
      // A newer press can pause this element before its queued play event reaches us.
      if (event.target.paused) {
        return;
      }
      var players = document.getElementsByTagName("audio");
      for (var i = 0; i < players.length; i++) {
        if (players[i] !== event.target && !players[i].paused) {
          players[i].pause();
        }
      }
    },
    true
  );

  function setupDemoJump(jump, tabs) {
    // The tabs alone are offscreen both before and after the demos.
    if (window.IntersectionObserver) {
      var intro = jump.parentNode;
      var reading = false;
      var atTabs = false;
      var observer = new IntersectionObserver(function (entries) {
        entries.forEach(function (entry) {
          if (entry.target === intro) reading = entry.isIntersecting;
          if (entry.target === tabs) atTabs = entry.isIntersecting;
        });
        jump.classList.toggle("is-hidden", !reading || atTabs);
      });
      observer.observe(intro);
      observer.observe(tabs);
      jump.classList.add("is-floating");
    }

    if (!window.matchMedia || !window.requestAnimationFrame) return;
    var reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
    var hover = window.matchMedia("(hover: hover)");
    var position = 0, velocity = 0, target = 0, last = 0, frame = null;

    function paint() {
      jump.style.setProperty("--jump-progress", String(Math.max(0, position)));
    }

    // Exact damped spring over the elapsed frame (20 rad/s, damping ratio 0.8).
    // Retargeting keeps the current velocity, even on a quick reversal.
    function step(now) {
      var dt = Math.max(0, now - last) / 1000;
      last = now;
      var offset = position - target;
      var decay = Math.exp(-16 * dt);
      var cos = Math.cos(12 * dt);
      var sin = Math.sin(12 * dt) / 12;
      position = target + decay * (offset * cos + (velocity + 16 * offset) * sin);
      velocity = decay * (velocity * cos - (16 * velocity + 400 * offset) * sin);
      if (Math.abs(position - target) < 0.001 && Math.abs(velocity) < 0.02) {
        position = target;
        velocity = 0;
        frame = null;
      } else {
        frame = requestAnimationFrame(step);
      }
      paint();
    }

    function retarget() {
      target = (hover.matches && jump.matches(":hover")) || jump.matches(":focus-visible") ? 1 : 0;
      if (reduced.matches) {
        if (frame !== null) cancelAnimationFrame(frame);
        frame = null;
        position = target;
        velocity = 0;
        paint();
      } else if (frame === null && target !== position) {
        last = performance.now();
        frame = requestAnimationFrame(step);
      }
    }

    paint();
    ["mouseenter", "mouseleave", "focus", "blur"].forEach(function (type) {
      jump.addEventListener(type, retarget);
    });
    if (reduced.addEventListener) {
      reduced.addEventListener("change", retarget);
      hover.addEventListener("change", retarget);
    }
    retarget();
  }

  var jump = document.getElementById("demo-jump");
  if (jump) setupDemoJump(jump, document.getElementById("demos"));

  var boxes = Array.prototype.slice.call(document.querySelectorAll("input.keep"));
  if (!boxes.length) {
    return;
  }

  var STORAGE_KEY = "hourglass-demo-picks";
  var TABS = ["seed", "hard_en", "raon", "asr"];
  var output = document.getElementById("picks-json");
  var count = document.getElementById("pick-count");
  var exportButton = document.getElementById("export-picks");
  var copyButton = document.getElementById("copy-picks");

  function loadPicks() {
    try {
      var parsed = JSON.parse(window.localStorage.getItem(STORAGE_KEY) || "{}");
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch (err) {
      return {};
    }
  }

  function savePicks(picks) {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(picks));
    } catch (err) {
      /* No storage: the ticks live only in this page. */
    }
  }

  function currentPicks() {
    var picks = {};
    TABS.forEach(function (tab) {
      picks[tab] = [];
    });
    boxes.forEach(function (box) {
      if (box.checked) {
        (picks[box.dataset.tab] = picks[box.dataset.tab] || []).push(box.dataset.row);
      }
    });
    return picks;
  }

  function picksJson(picks) {
    var lines = TABS.map(function (tab) {
      return "  " + JSON.stringify(tab) + ": " + JSON.stringify(picks[tab]);
    });
    return "{\n" + lines.join(",\n") + "\n}\n";
  }

  function showCount(picks) {
    var parts = TABS.map(function (tab) {
      return tab + " " + picks[tab].length;
    });
    var total = TABS.reduce(function (n, tab) {
      return n + picks[tab].length;
    }, 0);
    count.textContent = total + " kept (" + parts.join(", ") + ")";
  }

  var stored = loadPicks();
  boxes.forEach(function (box) {
    var ids = stored[box.dataset.tab];
    box.checked = Array.isArray(ids) && ids.indexOf(box.dataset.row) !== -1;
    box.addEventListener("change", function () {
      var picks = currentPicks();
      savePicks(picks);
      showCount(picks);
    });
  });
  showCount(currentPicks());

  exportButton.addEventListener("click", function () {
    output.value = picksJson(currentPicks());
    output.focus();
    output.select();
  });

  function copied() {
    copyButton.textContent = "Copied";
    window.setTimeout(function () {
      copyButton.textContent = "Copy";
    }, 1500);
  }

  function copyBySelection() {
    output.focus();
    output.select();
    try {
      if (document.execCommand("copy")) {
        copied();
      }
    } catch (err) {
      /* Nothing more to try: the text stays selected for a manual copy. */
    }
  }

  copyButton.addEventListener("click", function () {
    if (!output.value) {
      output.value = picksJson(currentPicks());
    }
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(output.value).then(copied, copyBySelection);
    } else {
      copyBySelection();
    }
  });
})();
