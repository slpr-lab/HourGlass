/* HourGlass demo page: anonymous usage events (see the privacy note in the page footer).
 *
 * Runs only on the deployed page: an http(s) page on one of the hosts the site settings list (the
 * script element's data-log-hosts), in a browser that can send (sendBeacon or fetch), for a visitor
 * who has not opted out with Do Not Track, Global Privacy Control or ?nolog=1 in the address.
 * Anywhere else (a page opened from disk, a local preview, a preview deployment, a mirror) it does
 * nothing at all. Following the page's own ?nolog=1 link drops what is queued and stops it. It sets no
 * cookies and uses no browser storage: `sid` is a random id kept in memory for one page load, so
 * events cannot be linked across visits.
 *
 * Events (sent to the page's Function at api/event, functions/api/event.js):
 *   view       page loaded: the active tab, the referring site's host name, a coarse touch-screen flag
 *   tab        a tab shown (Bootstrap's shown.bs.tab)
 *   play, end  an <audio> element starts or reaches its end
 *   listen     seconds of forward playback of one element, sent on pause, end, or when the page is hidden
 *   seek       where a seek ended, once the position has rested for SEEK_REST_MS
 *   baselines  a card's "Show baselines" block opened
 *   output     the system chosen to follow the prompt in a combined player (the hg:output event,
 *              detail {card, sys}: the card's audio folder and the output's file stem)
 *   link       a click on a resource button that is a link (a[data-link]: sys is its data-link, paper, weights
 *              or code, with _bottom in the footer row; tab the tab shown), sent at once since the link opens
 *              another tab or leaves the page; a pending "coming soon" button is not a link and is not logged
 *   leave      seconds the page was visible, on pagehide
 * The tab, card and system of an audio event come from the element's src
 * (audio/<tab>/<card>/<system>.<ext>, or audio-range/... in Safari and iOS browsers, see
 * static/merged-player.js): the system is the file stem (prompt, ours, truth, input or a
 * baseline key), as in hg:output's detail. Nothing on the page is changed and the players need no
 * hook: the listeners sit on document in the capture phase, where media and toggle events arrive
 * even though they do not bubble.
 *
 * Events are queued and sent when 20 are waiting, every FLUSH_MS, and when the page is hidden or left:
 * navigator.sendBeacon with a text/plain Blob, or fetch with keepalive when the beacon is refused.
 *
 * When logging runs and the page's script element names a Cloudflare Web Analytics site token
 * (data-analytics-token), the Web Analytics beacon is added as well, so the same opt-out covers it.
 *
 * Every part is wrapped: an error here never reaches the page. The helpers before the page code are
 * pure; node's tests load them through module.exports.
 */
(function () {
  "use strict";

  var ENDPOINT = "api/event"; // relative to the page, like every other reference on it
  var BEACON_SRC = "https://static.cloudflareinsights.com/beacon.min.js";
  var MAX_EVENTS = 20; // per request; the Function refuses more
  var MAX_BYTES = 3500; // per request body; the Function refuses over 4096
  var FLUSH_MS = 10000;
  var MAX_GAP = 1.5; // seconds between two playback readings; a larger step is a seek, not listening
  var SEEK_REST_MS = 600;
  var MIN_SEEK = 0.25; // seconds; a seek to the very start is a player rewinding, not a visitor seeking
  var SWITCH_MS = 1000; // seeks this soon after an output switch come from the switch
  var MAX_SEC = 3600;
  var MAX_POS = 600;
  var NOLOG_HREF = "?nolog=1"; // the privacy note's opt-out link

  function isNumber(value) {
    return typeof value === "number" && isFinite(value);
  }

  /* Do Not Track, Global Privacy Control, or nolog=1 in the query string. */
  function optedOut(nav, win, search) {
    var dnt = (nav && (nav.doNotTrack || nav.msDoNotTrack)) || (win && win.doNotTrack);
    if (dnt === "1" || dnt === "yes") {
      return true;
    }
    if (nav && nav.globalPrivacyControl === true) {
      return true;
    }
    return /(?:^\?|&)nolog=1(?:&|$)/.test(search || "");
  }

  /* The host names of the page's data-log-hosts attribute (space-separated). */
  function logHosts(value) {
    return String(value || "").split(/\s+/).filter(Boolean);
  }

  /* Whether `hostname` is exactly one of `hosts` (ignoring case and a trailing dot). */
  function hostListed(hostname, hosts) {
    var host = String(hostname || "").toLowerCase().replace(/\.$/, "");
    return host !== "" && hosts.indexOf(host) >= 0;
  }

  function loggingEnabled(loc, nav, win, hosts) {
    if (!loc || (loc.protocol !== "https:" && loc.protocol !== "http:") || !hostListed(loc.hostname, hosts)) {
      return false;
    }
    if (optedOut(nav, win, loc.search)) {
      return false;
    }
    return Boolean((nav && nav.sendBeacon) || (win && win.fetch));
  }

  function systemName(name) {
    return String(name).replace(/[^A-Za-z0-9._-]/g, "_").slice(0, 40);
  }

  function cardName(id) {
    return String(id).replace(/[^A-Za-z0-9._-]/g, "_").slice(0, 128);
  }

  /* {tab, card, sys} of an audio path audio/<tab>/<card>/<name>.<ext> (relative or absolute), or null. The
   * byte-range path audio-range/<tab>/<card>/<name>.<ext> (static/merged-player.js gives it to the <audio>
   * elements in Safari and iOS browsers) is read the same way. */
  function parseAudioSrc(src) {
    var path = String(src || "").split(/[?#]/)[0];
    try {
      path = decodeURIComponent(path);
    } catch (err) {
      return null;
    }
    var match = /(?:^|\/)audio(?:-range)?\/([a-z_]+)\/([^\/]+)\/([^\/]+)$/.exec(path);
    if (!match) {
      return null;
    }
    var dot = match[3].lastIndexOf(".");
    if (dot <= 0) {
      return null;
    }
    return { tab: match[1], card: cardName(match[2]), sys: systemName(match[3].slice(0, dot)) };
  }

  /* The host name of a referrer URL, or null. */
  function refHost(referrer) {
    if (!referrer) {
      return null;
    }
    var host;
    try {
      host = new URL(referrer).hostname.toLowerCase();
    } catch (err) {
      return null;
    }
    return /^[a-z0-9.-]{1,100}$/.test(host) ? host : null;
  }

  function round1(value, max) {
    return Math.round(Math.min(Math.max(value, 0), max) * 10) / 10;
  }

  /* One event as sent: the type and the fields that have a value; seconds and positions to 0.1 s. */
  function shapeEvent(type, fields) {
    var event = { type: type };
    var f = fields || {};
    if (f.tab) {
      event.tab = f.tab;
    }
    if (f.card) {
      event.card = f.card;
    }
    if (f.sys) {
      event.sys = f.sys;
    }
    if (isNumber(f.sec)) {
      event.sec = round1(f.sec, MAX_SEC);
    }
    if (isNumber(f.pos)) {
      event.pos = round1(f.pos, MAX_POS);
    }
    if (f.ref) {
      event.ref = f.ref;
    }
    if (f.mobile === 0 || f.mobile === 1) {
      event.mobile = f.mobile;
    }
    return event;
  }

  /* Add forward playback since the last reading to meter.acc ({last, acc}); last null starts afresh. */
  function advance(meter, time) {
    if (!isNumber(time)) {
      return meter;
    }
    if (meter.last !== null) {
      var step = time - meter.last;
      if (step > 0 && step <= MAX_GAP) {
        meter.acc += step;
      }
    }
    meter.last = time;
    return meter;
  }

  /* The request bodies for `events`, in order: each at most MAX_EVENTS events and MAX_BYTES long. */
  function payloads(v, sid, events) {
    var out = [];
    var group = [];
    function body(list) {
      return JSON.stringify({ v: v, sid: sid, events: list });
    }
    for (var i = 0; i < events.length; i++) {
      var next = group.concat([events[i]]);
      if (group.length && (next.length > MAX_EVENTS || body(next).length > MAX_BYTES)) {
        out.push(body(group));
        group = [events[i]];
      } else {
        group = next;
      }
    }
    if (group.length) {
      out.push(body(group));
    }
    return out;
  }

  /* A queue that hands each request body to send(body): when MAX_EVENTS are waiting, or on flush(). */
  function makeQueue(v, sid, send) {
    var waiting = [];
    var queue = {
      push: function (event) {
        waiting.push(event);
        if (waiting.length >= MAX_EVENTS) {
          queue.flush();
        }
      },
      flush: function () {
        if (!waiting.length) {
          return;
        }
        var batch = waiting;
        waiting = [];
        payloads(v, sid, batch).forEach(send);
      },
      clear: function () {
        waiting = [];
      },
      size: function () {
        return waiting.length;
      }
    };
    return queue;
  }

  /* 16 random characters from [a-z0-9]. */
  function newSid(cryptoObject) {
    var chars = "abcdefghijklmnopqrstuvwxyz0123456789";
    var bytes = null;
    try {
      if (cryptoObject && cryptoObject.getRandomValues) {
        bytes = cryptoObject.getRandomValues(new Uint8Array(16));
      }
    } catch (err) {
      bytes = null;
    }
    var out = "";
    for (var i = 0; i < 16; i++) {
      out += chars.charAt((bytes ? bytes[i] : Math.floor(Math.random() * 256)) % chars.length);
    }
    return out;
  }

  function analyticsToken(value) {
    return typeof value === "string" && /^[0-9a-f]{32}$/.test(value) ? value : null;
  }

  /* The page's build id: the 12 digits render.py stamps (data-build), or null. */
  function buildId(value) {
    return typeof value === "string" && /^[0-9]{12}$/.test(value) ? value : null;
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      BEACON_SRC: BEACON_SRC,
      ENDPOINT: ENDPOINT,
      FLUSH_MS: FLUSH_MS,
      MAX_BYTES: MAX_BYTES,
      MAX_EVENTS: MAX_EVENTS,
      advance: advance,
      analyticsToken: analyticsToken,
      buildId: buildId,
      cardName: cardName,
      hostListed: hostListed,
      logHosts: logHosts,
      loggingEnabled: loggingEnabled,
      makeQueue: makeQueue,
      newSid: newSid,
      optedOut: optedOut,
      parseAudioSrc: parseAudioSrc,
      payloads: payloads,
      refHost: refHost,
      shapeEvent: shapeEvent,
      systemName: systemName
    };
  }
  if (typeof document === "undefined") {
    return;
  }

  /* ---- the page ------------------------------------------------------------------------------ */

  try {
    var win = window;
    var nav = win.navigator;
    var script = document.currentScript || document.querySelector("script[data-build]");
    var attr = function (name) {
      return script && script.getAttribute ? script.getAttribute(name) : null;
    };
    if (!loggingEnabled(win.location, nav, win, logHosts(attr("data-log-hosts")))) {
      return;
    }
    var noop = function () {};
    var stopped = false; // the visitor followed the page's ?nolog=1 link

    var send = function (body) {
      try {
        if (nav.sendBeacon && nav.sendBeacon(ENDPOINT, new Blob([body], { type: "text/plain" }))) {
          return;
        }
      } catch (err) {
        /* Refused (too large, or blocked): try fetch. */
      }
      try {
        if (win.fetch) {
          var pending = win.fetch(ENDPOINT, {
            method: "POST",
            body: body,
            headers: { "Content-Type": "text/plain" },
            keepalive: true,
            credentials: "omit",
            mode: "same-origin"
          });
          if (pending && typeof pending.catch === "function") {
            pending.catch(noop);
          }
        }
      } catch (err) {
        /* Nothing more to try; the event is lost. */
      }
    };
    var queue = makeQueue(buildId(attr("data-build")), newSid(win.crypto), send);

    /* Run a listener unless logging was stopped; any error stays here. */
    var guard = function (listener) {
      return function (event) {
        if (stopped) {
          return;
        }
        try {
          listener(event);
        } catch (err) {
          /* Logging failed; the page goes on. */
        }
      };
    };

    var now = function () {
      return win.performance && win.performance.now ? win.performance.now() : new Date().getTime();
    };

    /* The key of the tab shown now (its button is #tab-<key>), or null. */
    var shownTab = function () {
      var active = document.querySelector(".demo-tabs .nav-link.active");
      var match = /^tab-([a-z_]+)$/.exec((active && active.id) || "");
      return match ? match[1] : null;
    };

    /* Visible time since the last leave event. */
    var activeMs = 0;
    var visibleSince = document.visibilityState === "hidden" ? null : now();
    var settleActive = function () {
      if (visibleSince !== null) {
        activeMs += now() - visibleSince;
        visibleSince = null;
      }
    };

    /* Per <audio> element: its listened-seconds meter and its pending seek. */
    var tracked = [];
    var recordOf = function (media) {
      for (var i = 0; i < tracked.length; i++) {
        if (tracked[i].media === media) {
          return tracked[i];
        }
      }
      var record = { media: media, meter: { last: null, acc: 0 }, seekTimer: null, seekPos: 0 };
      tracked.push(record);
      return record;
    };
    var audioOf = function (event) {
      var media = event && event.target;
      return media && media.tagName === "AUDIO" ? media : null;
    };
    var infoOf = function (media) {
      // A failed FLAC seek can replace the source with a page-local WAV blob.
      return parseAudioSrc(media.getAttribute("data-audio-src") || media.getAttribute("src"));
    };

    /* The tab and card of the card that holds `node`: from a combined player's container, else from the
     * first <audio> of the card. */
    var cardInfo = function (node) {
      if (!node || !node.getAttribute) {
        return null;
      }
      var src = node.getAttribute("data-prompt-src") || node.getAttribute("data-input-src");
      if (!src && node.closest) {
        var card = node.closest(".sample");
        var media = card && card.querySelector("audio[src]");
        src = media && media.getAttribute("src");
      }
      return src ? parseAudioSrc(src) : null;
    };

    var flushListen = function (record) {
      var info = infoOf(record.media);
      if (info && record.meter.acc >= 0.05) {
        queue.push(shapeEvent("listen", { tab: info.tab, card: info.card, sys: info.sys, sec: record.meter.acc }));
      }
      record.meter.acc = 0;
    };
    var fireSeek = function (record) {
      record.seekTimer = null;
      var info = infoOf(record.media);
      if (info) {
        queue.push(shapeEvent("seek", { tab: info.tab, card: info.card, sys: info.sys, pos: record.seekPos }));
      }
    };
    var settleRecord = function (record) {
      if (record.seekTimer !== null) {
        win.clearTimeout(record.seekTimer);
        fireSeek(record);
      }
      flushListen(record);
    };
    var settleAudio = function () {
      tracked.forEach(settleRecord);
    };

    var lastSwitch = -Infinity;
    var listen = function (type, listener) {
      document.addEventListener(type, guard(listener), true);
    };

    listen("hg:release", function (event) {
      var media = audioOf(event);
      if (media) {
        var record = recordOf(media);
        settleRecord(record);
        record.meter.last = null;
      }
    });
    listen("play", function (event) {
      var media = audioOf(event);
      var info = media && infoOf(media);
      if (info) {
        recordOf(media).meter.last = media.currentTime;
        queue.push(shapeEvent("play", info));
      }
    });
    listen("timeupdate", function (event) {
      var media = audioOf(event);
      if (media) {
        advance(recordOf(media).meter, media.currentTime);
      }
    });
    listen("pause", function (event) {
      var media = audioOf(event);
      if (media) {
        flushListen(recordOf(media));
      }
    });
    listen("ended", function (event) {
      var media = audioOf(event);
      var info = media && infoOf(media);
      if (info) {
        flushListen(recordOf(media));
        queue.push(shapeEvent("end", info));
      }
    });
    listen("seeking", function (event) {
      var media = audioOf(event);
      if (media) {
        recordOf(media).meter.last = null;
      }
    });
    listen("seeked", function (event) {
      var media = audioOf(event);
      if (!media) {
        return;
      }
      var record = recordOf(media);
      var pos = media.currentTime;
      record.meter.last = pos;
      if (record.seekTimer !== null) {
        win.clearTimeout(record.seekTimer);
        record.seekTimer = null;
      }
      if (!isNumber(pos) || pos < MIN_SEEK || now() - lastSwitch < SWITCH_MS) {
        return;
      }
      record.seekPos = pos;
      record.seekTimer = win.setTimeout(guard(function () {
        fireSeek(record);
      }), SEEK_REST_MS);
    });
    listen("toggle", function (event) {
      var block = event.target;
      if (block && block.tagName === "DETAILS" && block.open && block.classList.contains("baselines")) {
        var info = cardInfo(block);
        if (info) {
          queue.push(shapeEvent("baselines", { tab: info.tab, card: info.card }));
        }
      }
    });
    listen("shown.bs.tab", function (event) {
      var match = /^tab-([a-z_]+)$/.exec((event.target && event.target.id) || "");
      if (match) {
        queue.push(shapeEvent("tab", { tab: match[1] }));
      }
    });
    /* The card comes from the element the event was dispatched on; detail.card in the shown tab is the
     * fallback. */
    listen("hg:output", function (event) {
      lastSwitch = now();
      var detail = event.detail || {};
      var info = cardInfo(event.target);
      if (!info && detail.card) {
        info = { tab: shownTab(), card: cardName(detail.card) };
      }
      if (info && detail.sys) {
        queue.push(shapeEvent("output", { tab: info.tab, card: info.card, sys: systemName(detail.sys) }));
      }
    });
    listen("visibilitychange", function () {
      if (document.visibilityState === "hidden") {
        settleActive();
        settleAudio();
        queue.flush();
      } else if (visibleSince === null) {
        visibleSince = now();
      }
    });
    win.addEventListener("pagehide", guard(function () {
      settleActive();
      settleAudio();
      queue.push(shapeEvent("leave", { sec: activeMs / 1000 }));
      activeMs = 0;
      visibleSince = document.visibilityState === "hidden" ? null : now();
      queue.flush();
    }));
    /* The privacy note's opt-out link: drop what is queued and log nothing more on this page. A resource button
     * (a link with data-link): one link event, sent at once. Only a primary click counts. */
    listen("click", function (event) {
      var link = event.target && event.target.closest ? event.target.closest("a") : null;
      if (!link) {
        return;
      }
      if (link.getAttribute("href") === NOLOG_HREF) {
        stopped = true;
        queue.clear();
        return;
      }
      var key = link.getAttribute("data-link");
      if (key && !event.button) {
        queue.push(shapeEvent("link", { tab: shownTab(), sys: systemName(key) }));
        queue.flush();
      }
    });
    win.setInterval(guard(queue.flush), FLUSH_MS);

    var coarse = win.matchMedia ? win.matchMedia("(pointer: coarse)").matches : false;
    queue.push(shapeEvent("view", {
      tab: shownTab(),
      ref: refHost(document.referrer),
      mobile: coarse ? 1 : 0
    }));

    var token = analyticsToken(attr("data-analytics-token"));
    if (token) {
      var beacon = document.createElement("script");
      beacon.type = "module"; // as in the snippet Cloudflare gives for this site
      beacon.src = BEACON_SRC;
      beacon.setAttribute("data-cf-beacon", JSON.stringify({ token: token }));
      (document.head || document.body).appendChild(beacon);
    }
  } catch (err) {
    /* Logging could not start; the page works without it. */
  }
})();
