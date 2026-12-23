/* HourGlass demo page: one player over one waveform.
 *
 * A TTS card's players block names its prompt and our output
 * (data-prompt-src, data-ours-src): the player plays the prompt, then the
 * output from 0. An ASR card's input block names its recording
 * (data-input-src): the same player with one part. The bars before the play
 * position take the part's colour (--hg-wave-input, then the output's), the
 * rest --hg-wave-unplayed, with a 1 px --hg-wave-divider line where the output
 * starts. Clicking a waveform seeks there, carrying playback from another
 * sample if one is playing. A mouse press does not focus the waveform. It is
 * also a keyboard slider (the left and right arrows step 1 s, Home and End
 * jump, Space and Enter play or pause). The colours are
 * CSS custom properties (style.css); this file repeats none of them.
 *
 * The output after the prompt can be chosen. The players block lists the
 * candidates in data-outputs, a JSON list of {key, label, src, kind, tier}
 * and a rate for a system with one: kind ours, truth or baseline, tier the
 * row of its button (main: ours and the ground truth; strong; more), rate its
 * sample rate ("24 kHz"), each src that of a native player on the card. It
 * holds a hidden group of toggle buttons (.mp-choices, one .mp-choice per
 * candidate, data-output = its key, the name without the rate). Once the
 * player is built the group moves under its legend, its buttons go into one
 * row per tier (.mp-choice-row) with ours and the ground truth emphasised
 * (mp-choice-ours, mp-choice-truth), and it shows. The third row (the
 * other baselines) starts hidden: a "More (N)" button (.mp-more, N its
 * buttons) at the end of the row before it shows or hides it (aria-expanded,
 * aria-controls naming the row); hiding it while one of its buttons has
 * focus moves focus to the toggle. While that row is hidden with the chosen
 * output in it, the toggle takes the pressed look (mp-more-selected) and its
 * name says so. It never changes the choice and dispatches nothing. The
 * legend names the chosen output with its rate. A choice plays that system's
 * own <audio> element after the prompt, in its colour (--hg-wave-ours, --hg-wave-truth,
 * --hg-wave-baseline); its waveform is decoded on its first selection and
 * kept. During the output the new one goes on from the same time (clamped to
 * its length; at its end it stops there); during the prompt the prompt goes
 * on and the new output follows; paused stays paused, except that after the
 * output has played to its end the player starts over. Each choice dispatches
 * a bubbling CustomEvent "hg:output" on the players block with detail
 * {card, sys}: the card's audio folder and the output's key.
 *
 * Native <audio> elements play the files. Each <noscript data-src> holds a
 * native control for visitors without scripting. With scripts enabled we
 * build the waveforms from those slots and create media only when needed.
 * main.js restores native controls for slots outside a working player.
 * Older pages with live audio elements can still use their own controls.
 * Every other player
 * on the page is left alone; the one-player-at-a-time rule in main.js pauses
 * these elements too, and the player follows their play, pause and ended
 * events. Between the prompt's end and the output's start the player still
 * shows itself as playing.
 *
 * The first two-part player built in a tab adds the colour note (COLOUR_NOTE)
 * under the tab's lead, so the note exists only where the colours do.
 *
 * A two-part player also labels its card's PROMPT and TARGET lines
 * (.card-texts): it adds mp-labelled, which shows their colour dots (style.css),
 * and on every choice the TARGET dot (.field-dot-target) takes the chosen
 * output's colour class, as the legend square does, and its description
 * (.field-note-target) becomes targetNote(role): "real recording" for the
 * ground truth, "generated speech" otherwise. The page writes the description
 * for ours, the first choice, so it is right before this script runs and
 * without it.
 *
 * The waveform and the length of each prompt, output of ours and ASR input
 * come from static/peaks.js (window.hourglassPeaks, written by each build:
 * page path -> "seconds:top:levels"), so they show before any audio is
 * fetched. Any other part's waveform comes from fetch + decodeAudioData (one
 * AudioContext for the page) when it is chosen or played; when that fails (a
 * file:// page refuses fetch) its bars are flat, split by the durations from
 * the elements' metadata, and playback is the same.
 *
 * Warming (makeWarmer) fetches files into the browser's HTTP cache before a
 * press, so the <audio> element takes them from there: the prompt (or input)
 * and the output of a card near the viewport in the tab shown, one file at a
 * time, prompts first, dropped from the queue when the card leaves, and held
 * back while any audio plays (it would slow that download), until a second
 * after playback stops; and the file of an output button that is hovered,
 * focused or touched, at any time, except a button in the hidden third row
 * (hiding the row also drops its buttons' files not yet started). Each file is
 * fetched once per page load, at most two at once, and none once 8 MB have
 * arrived. Nothing is warmed with Save-Data on or on a 2g link, and nothing
 * near the viewport on a 3g link (navigator.connection, where the browser has
 * it). Warming only fetches: it never touches an <audio> element, so the
 * logger sees nothing of it, and a failure is silent.
 *
 * A press (play, or an output chosen) also fetches the parts it is about to
 * play that no fetch has asked for yet, before their <audio> elements do,
 * whatever the connection: Pages answers a Range request for a static file
 * with the whole file, and Chromium can seek only in a clip whose bytes come
 * from the HTTP cache (which answers ranges), not in one the element fetched
 * itself.
 *
 * Byte ranges for Safari. Safari and every browser on iOS and iPadOS ask for
 * audio in Range requests and start a clip only after a long wait when the
 * answer is the whole file. On such a browser (needsRanges, decided once when
 * this script starts) an element's src moves from audio/... to audio-range/...
 * (rangeSrc, the ?v= version kept), a path that a Pages Function
 * (functions/audio-range/[[path]].js) serves in byte ranges from the same
 * static file. It moves only right before the player first uses that element
 * (claim): before it plays it, primes it as the next part, loads it for its
 * metadata, or seeks in it. Every other element keeps its src, and the player
 * calls pause() only on an element that plays (halt; main.js does the same).
 * In Safari, a src change sets up the element's media player and a pause() on
 * an element that has never loaded starts its media resource selection; doing
 * either for the page's ~600 elements froze the page for about two minutes
 * (measured). An element that has
 * loaded or plays already (started from its own controls) keeps its file. A
 * moved element whose file fails to load goes back to its audio/ path once
 * (fallBackOnError) and plays on if it was playing or a press asked it to. A
 * page opened from disk (file://) keeps every path.
 * The warming and decoding fetches stay on audio/... for every browser:
 * they send no Range header. Other browsers keep every URL as the page has it.
 * Safari on a Mac and the browsers of iPhone, iPad and iPod (rangeNotice: a
 * user agent the detection cannot place gets none) send one probe per page
 * load, a HEAD request with no caching for the first audio file at its
 * audio-range/ path. On a day the site's daily Functions quota is used up,
 * Pages serves that path as the static file, without the Function's
 * Accept-Ranges header (rangesMissing), and the page shows its notice once,
 * before the first tab pane: RANGE_NOTICE_MAC on a Mac, RANGE_NOTICE_IOS on
 * the others. A failed or refused probe shows nothing, and so does a page
 * without a player.
 *
 * Keyboard (keyAction, currentCard). Once a player is built, one keydown
 * listener on the document acts on the current card, always a card in view in
 * the tab pane shown: the card that holds the focused element; else the card
 * last pressed or played; else the card nearest the middle of the viewport.
 * In view means that at least a third of the viewport's height or half the
 * card, whichever is less, shows; a card peeking in by a few pixels is not.
 * A card out of view is never the current one, except the card an up or down
 * arrow is still scrolling to (so quick presses go on from it); that ends
 * when it shows, on a scroll or press of the visitor's own, or after a
 * second. Space plays or pauses;
 * the left and right arrows choose the previous or next output button, in row
 * order, without wrapping (a button in the hidden third row opens it through
 * its toggle; a held arrow moves one button); 1-9 the n-th button; the up and
 * down arrows stop the card and move focus to the play button of the previous
 * or next card, scrolled to the middle of the viewport (smoothly, unless the
 * visitor asks for reduced motion), never starting it. With no card in view,
 * the down arrow goes to the first card whose top is below the viewport's top
 * and the up arrow to the last card whose bottom is above the viewport's
 * bottom; at the first and last card they scroll the page.
 * Shift with the left or right arrow seeks 1 s; ? the help (below). Each action
 * goes through the card's own press paths (toggle, the output button's choice,
 * the seek), so the page and its log see what a mouse press gives, and only
 * that card's media are used. A chosen output's button label is read out in a
 * polite live region. Keys are left alone with Ctrl, Meta or Alt, while
 * composing, on fields and other elements with keys of their own, on the tabs
 * (all but the help's keys), for Space on a button, link or summary outside
 * the player or on one in it whose focus came from the keyboard, and, on the
 * focused waveform, for its own keys (all four arrows seek there, as on a
 * standard slider; Tab out of it to move cards).
 * How focus arrived is tracked, not read from :focus-visible (a keydown turns
 * that on in Chromium): a pointerdown (mouse, pen or touch) makes focus from
 * then on the pointer's, a Tab or the page's up and down arrows the
 * keyboard's; a mousedown without a pointerdown (an assistive technology's
 * click) changes nothing. On a player's button a mouse press focused (Chrome,
 * and Firefox outside macOS, do; Safari focuses none), Space is the page's, so
 * keys mean the same right after a press as before it. The page itself moves
 * focus only with the up and down arrows (and to the play button after a key
 * picks an output): a mouse press anywhere in a card makes it the current
 * one, and focus outside that card leaves for the body. A tab clicked after a
 * pointerdown on it lets its focus go too, so the up and down arrows then move
 * cards. The keyup
 * of a Space the page took is taken too, so no browser can activate the
 * focused button a second time on it. Tab is taken only by the help, a modal
 * dialog at the end of the body that lists the keys (KB_ROWS): ? or Escape
 * hides it; while it shows, its Close button has focus, Tab and Shift+Tab stay
 * on that button and the other keys are not the page's. When it hides, focus
 * goes back where it was, as it had arrived. A hint line right after the tab
 * list names the ? key, only when the dialog exists; the stylesheet hides it
 * on touch-only devices.
 *
 * The helpers before the DOM code are pure; node's tests load them through
 * module.exports.
 */
(function () {
  "use strict";

  /* Colour role -> the custom property that holds its colour. */
  var ROLE_PROPERTIES = {
    input: "--hg-wave-input", // a played prompt or ASR input
    ours: "--hg-wave-ours", // played output of ours
    truth: "--hg-wave-truth", // played ground truth
    baseline: "--hg-wave-baseline", // played output of a baseline
    unplayed: "--hg-wave-unplayed",
    divider: "--hg-wave-divider" // the line where the output starts
  };
  /* Kind of an output in data-outputs -> its colour role. */
  var KIND_ROLES = { ours: "ours", truth: "truth", baseline: "baseline" };
  /* The rows of output buttons, in order (data-outputs' tier); an entry without one goes by its kind. */
  var TIERS = ["main", "strong", "more"];
  var KIND_TIERS = { ours: "main", truth: "main", baseline: "strong" };
  var FINE_RATE = 200; // waveform peaks kept per second of audio
  var FLAT_HEIGHT = 0.3; // bar height, as a fraction of the canvas, without a waveform
  var KEY_STEP = 1; // seconds per arrow on the waveform slider, and per Shift+left or right arrow on the page
  // The slider's own keys (its keydown): all four arrows seek there, as on a standard slider.
  var WAVE_KEYS = [" ", "Enter", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"];
  var COLOUR_NOTE = "The prompt is shown in blue and the selected output after it; HourGlass in orange.";
  var TARGET_NOTE = "generated speech"; // the TARGET line's description for an output of ours or a baseline
  var TARGET_NOTE_REAL = "real recording"; // ... and for the ground truth
  // The keyboard's hint line, right after the tab list (its middle part shown as a key), and its list of keys, the
  // help dialog: title, column heads, [key, action] rows (in a key cell each word but "+" and "to" is a key) and
  // the label of its button.
  var KB_HINT = ["Keyboard: press ", "?", " for shortcuts."];
  var KB_TITLE = "Keyboard shortcuts";
  var KB_HEAD = ["Key", "Action"];
  var KB_ROWS = [
    ["Space", "Play or pause"],
    ["← →", "Previous or next system"],
    ["1 to 9", "System by its position"],
    ["↑ ↓", "Previous or next sample"],
    ["Shift + ← →", "Back or forward 1 s"],
    ["?", "Show or hide this list"],
    ["Esc", "Close"]
  ];
  var KB_CLOSE = "Close";
  var PEAK_LEVELS = "0123456789abcdefghijklmnopqrstuv"; // static/peaks.js: one character per step, 32 levels
  var PEAKS = /^(\d+(?:\.\d+)?):(\d+(?:\.\d+)?):([0-9a-v]+)$/; // "seconds:top:levels"
  // Warming. Chromium starts a WAV clip only once (nearly) all of it has arrived, so two files fetched at once
  // each arrive later: one near-viewport file at a time, prompts first. The second slot is for a hovered output
  // button, a likely next press. The byte cap is about fourteen cards' prompt and output (one tab), a few
  // seconds of a 4G link; the near-viewport guesses never exceed it, however far the visitor scrolls.
  var WARM_SLOTS = 2;
  var WARM_NEAR_SLOTS = 1;
  var WARM_BYTES = 8000000;
  var WARM_EVENTS = ["pointerenter", "focus", "pointerdown", "touchstart"]; // on an output button
  var WARM_RESUME_MS = 1000; // after playback stops, near-viewport warming goes on this much later
  // Byte ranges for Safari (see the header): the notice on a Mac, and on an iPhone, iPad or iPod.
  var RANGE_NOTICE_MAC =
    "Safari is slow to start audio on this page right now; playback begins after a wait. " +
    "For instant playback, open it in Chrome or Firefox.";
  var RANGE_NOTICE_IOS =
    "Browsers on iPhone and iPad are slow to start audio on this page right now; playback begins after a wait. " +
    "For instant playback, open it on a computer in Chrome or Firefox.";
  var STATIC_AUDIO = /^(\/?)audio\//; // a page audio path, relative or from the root
  var RANGE_AUDIO = "audio-range/"; // its byte-range path, served by functions/audio-range/[[path]].js

  function isDuration(value) {
    return typeof value === "number" && isFinite(value) && value > 0;
  }

  function totalOf(durations) {
    var total = 0;
    for (var i = 0; i < durations.length; i++) {
      if (!isDuration(durations[i])) {
        return NaN;
      }
      total += durations[i];
    }
    return durations.length ? total : NaN;
  }

  /* Where each part starts, as a fraction of the whole; null until every duration is known. */
  function partStarts(durations) {
    var total = totalOf(durations);
    if (!(total > 0)) {
      return null;
    }
    var starts = [];
    var at = 0;
    for (var i = 0; i < durations.length; i++) {
      starts.push(at / total);
      at += durations[i];
    }
    return starts;
  }

  /* A position x in [0, 1] over all parts -> {part, time}; a boundary belongs to the next part. */
  function locate(x, durations) {
    var total = totalOf(durations);
    if (!(total > 0)) {
      return { part: 0, time: 0 };
    }
    var t = (x > 0 ? (x < 1 ? x : 1) : 0) * total;
    var last = durations.length - 1;
    for (var i = 0; i < last; i++) {
      if (t < durations[i]) {
        return { part: i, time: t };
      }
      t -= durations[i];
    }
    return { part: last, time: Math.min(t, durations[last]) };
  }

  /* The colour role of a bar at barFraction: its part's role once played, else "unplayed". */
  function colourFor(barFraction, playedFraction, starts, roles) {
    if (!(barFraction < playedFraction)) {
      return "unplayed";
    }
    var part = 0;
    for (var i = 1; i < starts.length; i++) {
      if (barFraction >= starts[i]) {
        part = i;
      }
    }
    return roles[part];
  }

  /* The role of each of `bars` bars, judged at its centre; all "unplayed" while starts is null. */
  function barRoles(bars, playedFraction, starts, roles) {
    var out = [];
    for (var i = 0; i < bars; i++) {
      out.push(starts === null ? "unplayed" : colourFor((i + 0.5) / bars, playedFraction, starts, roles));
    }
    return out;
  }

  /* The largest absolute sample in each of `bars` equal blocks of `samples`. */
  function peaks(samples, bars) {
    var out = [];
    var n = samples.length;
    for (var i = 0; i < bars; i++) {
      var start = Math.floor((i * n) / bars);
      var end = Math.max(start + 1, Math.floor(((i + 1) * n) / bars));
      var peak = 0;
      for (var j = start; j < end && j < n; j++) {
        var value = Math.abs(samples[j]);
        if (value > peak) {
          peak = value;
        }
      }
      out.push(peak);
    }
    return out;
  }

  /* Peaks of a decoded buffer, `rate` per second, the louder channel at each one. */
  function bufferPeaks(buffer, rate) {
    var bars = Math.max(1, Math.round(buffer.duration * rate));
    var out = null;
    for (var c = 0; c < buffer.numberOfChannels; c++) {
      var channel = peaks(buffer.getChannelData(c), bars);
      if (out === null) {
        out = channel;
      } else {
        for (var i = 0; i < bars; i++) {
          out[i] = Math.max(out[i], channel[i]);
        }
      }
    }
    return out || [];
  }

  /* Bar heights in [0, 1], scaled to the loudest bar; flat bars when there is no waveform. */
  function barHeights(fine, bars) {
    var out = [];
    var i;
    if (!fine) {
      for (i = 0; i < bars; i++) {
        out.push(FLAT_HEIGHT);
      }
      return out;
    }
    var raw = peaks(fine, bars);
    var top = 0;
    for (i = 0; i < bars; i++) {
      top = Math.max(top, raw[i]);
    }
    for (i = 0; i < bars; i++) {
      out.push(top > 0 ? raw[i] / top : 0);
    }
    return out;
  }

  function formatTime(seconds) {
    if (!(seconds >= 0) || !isFinite(seconds)) {
      return "-:--";
    }
    var whole = Math.floor(seconds);
    var rest = whole % 60;
    return Math.floor(whole / 60) + ":" + (rest < 10 ? "0" : "") + rest;
  }

  /* The time a key on the waveform slider moves to, clamped to [0, total]; null for any other key. As on a standard
   * slider, the left and down arrows go back and the right and up arrows forward; off the slider the up and down
   * arrows are the page's card moves (keyAction). */
  function seekTarget(key, now, total) {
    var to;
    if (key === "ArrowLeft" || key === "ArrowDown") {
      to = now - KEY_STEP;
    } else if (key === "ArrowRight" || key === "ArrowUp") {
      to = now + KEY_STEP;
    } else if (key === "Home") {
      to = 0;
    } else if (key === "End") {
      to = total;
    } else {
      return null;
    }
    return to < 0 ? 0 : to > total ? total : to;
  }

  /* The page's action for a key (event.key, so any keyboard layout) pressed with `mods` ({shift, ctrl, meta, alt,
   * composing}) on an element described by `ctx`: inText, an element with keys of its own (a field, a select,
   * editable content, a native media player); onTab, a tab of the tab list; focusVisibleControl, a button, link or
   * summary that keeps its native Space: one outside the player, or one in it whose focus came from the keyboard
   * (Tab, or the page's up and down arrows), not from a mouse press; inWaveform, the waveform slider; helpOpen, the
   * help dialog shown. One of
   * "toggle", "prev-output", "next-output", "pick:1" to "pick:9", "prev-card", "next-card", "seek:-1", "seek:1",
   * "help" and "close-help"; null leaves the key to the browser and the focused element. Only the arrows read Shift:
   * ? and, on some layouts, the digits come with it. */
  function keyAction(key, mods, ctx) {
    if (mods.ctrl || mods.meta || mods.alt || mods.composing || ctx.inText) {
      return null; // the browser's and the system's shortcuts, and typing
    }
    if (key === "?") {
      return "help"; // on a tab too: it has no meaning there
    }
    if (ctx.helpOpen) {
      return key === "Escape" ? "close-help" : null;
    }
    if (ctx.onTab) {
      return null; // the tab list's own keys (Bootstrap's arrows, Home and End)
    }
    if (key === " " && ctx.focusVisibleControl) {
      return null; // Space (like Enter, which is no shortcut) activates the control as it always does
    }
    if (ctx.inWaveform && WAVE_KEYS.indexOf(key) >= 0) {
      return null; // the slider's own keys, Shift or not: its keydown listener handles them
    }
    if (key === " ") {
      return "toggle";
    }
    if (key === "ArrowLeft") {
      return mods.shift ? "seek:-1" : "prev-output";
    }
    if (key === "ArrowRight") {
      return mods.shift ? "seek:1" : "next-output";
    }
    if (key === "ArrowUp") {
      return "prev-card";
    }
    if (key === "ArrowDown") {
      return "next-card";
    }
    return /^[1-9]$/.test(key) ? "pick:" + key : null;
  }

  /* aria-valuemax / -valuenow in whole seconds, as formatTime shows them, and aria-valuetext with the
   * part name when there are two; so the attributes change at most once a second while playing. */
  function sliderState(now, durations, current, names) {
    var total = totalOf(durations);
    var max = total > 0 ? Math.floor(total) : 0;
    var text = formatTime(now) + " of " + formatTime(total);
    if (names.length > 1) {
      text += ", " + names[current];
    }
    var whole = now > 0 ? Math.floor(now) : 0;
    return { max: max, now: Math.min(max, whole), text: text };
  }

  /* The description after TARGET for the chosen output's colour role: the ground truth is a real recording. */
  function targetNote(role) {
    return role === "truth" ? TARGET_NOTE_REAL : TARGET_NOTE;
  }

  /* The colour role of an output of `kind` (ours, truth or baseline); null for anything else. */
  function roleOf(kind) {
    return Object.prototype.hasOwnProperty.call(KIND_ROLES, kind) ? KIND_ROLES[kind] : null;
  }

  /* Where playback goes when the output changes at `spot` ({part, time}): the prompt part is kept; in the
   * output part the same time, clamped to the new output's `length` once that is known. */
  function switchSpot(spot, length) {
    if (spot.part === 0 || !isDuration(length)) {
      return { part: spot.part, time: spot.time };
    }
    return { part: spot.part, time: Math.min(spot.time, length) };
  }

  /* The outputs of a data-outputs value, in order: entries with a string key, label and src and a known
   * kind, the first of each key, each with its row (tier: main, strong or more; by kind when absent) and its
   * sample-rate label (rate, "" when absent); null when the value is not a JSON list. */
  function parseOutputs(text) {
    var list;
    try {
      list = JSON.parse(text);
    } catch (err) {
      return null;
    }
    if (!Array.isArray(list)) {
      return null;
    }
    var out = [];
    var seen = {};
    list.forEach(function (entry) {
      if (!entry || typeof entry !== "object") {
        return;
      }
      var fields = [entry.key, entry.label, entry.src];
      var strings = fields.every(function (value) { return typeof value === "string" && value !== ""; });
      if (!strings || roleOf(entry.kind) === null || Object.prototype.hasOwnProperty.call(seen, entry.key)) {
        return;
      }
      seen[entry.key] = true;
      var tier = TIERS.indexOf(entry.tier) >= 0 ? entry.tier : KIND_TIERS[entry.kind];
      var rate = typeof entry.rate === "string" ? entry.rate : "";
      out.push({ key: entry.key, label: entry.label, src: entry.src, kind: entry.kind, tier: tier, rate: rate });
    });
    return out;
  }

  /* A part's or output's name with its sample rate when it has one: "F5-TTS (24 kHz)". */
  function fullName(item) {
    return item.rate ? item.label + " (" + item.rate + ")" : item.label;
  }

  /* The detail of an hg:output event: the card's folder (audio/<tab>/<card>/<file>) and the output's key. */
  function outputDetail(src, key) {
    var segments = src.split("/");
    return { card: segments.length === 4 ? segments[2] : "", sys: key };
  }

  /* A value of static/peaks.js, "seconds:top:levels" -> {duration, fine}, `fine` FINE_RATE per second: each
   * entry is its step's level (the steps spread evenly over the duration) times top / 31; null when malformed. */
  function parsePeaks(text) {
    var match = PEAKS.exec(typeof text === "string" ? text : "");
    if (!match) {
      return null;
    }
    var duration = parseFloat(match[1]);
    var top = parseFloat(match[2]);
    var levels = match[3];
    if (!isDuration(duration) || !(top >= 0) || !isFinite(top)) {
      return null;
    }
    var n = Math.max(1, Math.round(duration * FINE_RATE));
    var fine = [];
    for (var i = 0; i < n; i++) {
      var level = PEAK_LEVELS.indexOf(levels.charAt(Math.floor((i * levels.length) / n)));
      fine.push((level / (PEAK_LEVELS.length - 1)) * top);
    }
    return { duration: duration, fine: fine };
  }

  /* The key of a page source in static/peaks.js: the path without its content version. */
  function peakKey(src) {
    return String(src).split(/[?#]/)[0];
  }

  /* Whether warming may run on this connection (navigator.connection, which some browsers lack): never with
   * Save-Data on or on a 2g link; for cards near the viewport (`near`, a guess) not on a 3g link either. */
  function warmAllowed(connection, near) {
    if (!connection) {
      return true;
    }
    if (connection.saveData === true) {
      return false;
    }
    var type = connection.effectiveType;
    if (type === "slow-2g" || type === "2g") {
      return false;
    }
    return !(near && type === "3g");
  }

  /* The kind of browser, from its user agent and navigator.maxTouchPoints, as far as byte ranges go: "ios" for every
   * browser on an iPhone, iPad or iPod (all of them are WebKit) and an iPad that asks for desktop sites (a
   * "Macintosh" user agent with a touch screen); null for Chrome, Chromium, Edge, Opera and Firefox, and any browser
   * on Windows, Linux, Android or ChromeOS, whose media stacks take the whole file; "mac" for Safari on a Mac (its
   * Version/ and Safari/ tokens); "unknown" for a user agent that fits none of these (or none at all), such as
   * another WebKit browser on a Mac. */
  function rangeBrowser(userAgent, maxTouchPoints) {
    var ua = typeof userAgent === "string" ? userAgent : "";
    if (/iPhone|iPad|iPod/.test(ua) || (/Macintosh/.test(ua) && maxTouchPoints > 1)) {
      return "ios";
    }
    if (/Chrome\/|Chromium\/|Edg\/|OPR\/|Opera|Firefox\//.test(ua) || /Windows|Android|Linux|CrOS/.test(ua)) {
      return null;
    }
    return /Macintosh/.test(ua) && /Version\/[\d.]+.*Safari\//.test(ua) ? "mac" : "unknown";
  }

  /* Whether this browser's media stack needs byte ranges (206) to start audio soon (rangeBrowser not null). A user
   * agent it cannot place counts as needing them: the byte-range path works for every browser. */
  function needsRanges(userAgent, maxTouchPoints) {
    return rangeBrowser(userAgent, maxTouchPoints) !== null;
  }

  /* The notice for a day without byte ranges on this browser: RANGE_NOTICE_MAC for Safari on a Mac,
   * RANGE_NOTICE_IOS on an iPhone, iPad or iPod; null for any other, a user agent it cannot place included. */
  function rangeNotice(userAgent, maxTouchPoints) {
    var kind = rangeBrowser(userAgent, maxTouchPoints);
    return kind === "mac" ? RANGE_NOTICE_MAC : kind === "ios" ? RANGE_NOTICE_IOS : null;
  }

  /* The byte-range path of a page audio path (audio/<tab>/<card>/<file>?v=... -> audio-range/...?v=...); any other
   * src is returned as it is. */
  function rangeSrc(src) {
    var text = String(src);
    return STATIC_AUDIO.test(text) ? text.replace(STATIC_AUDIO, "$1" + RANGE_AUDIO) : text;
  }

  /* Whether the probe's response says the byte-range Function did not run: an ok response without its
   * Accept-Ranges: bytes. A response that is not ok (or none) says nothing. */
  function rangesMissing(response) {
    if (!response || !response.ok || !response.headers) {
      return false;
    }
    return !/(^|[\s,])bytes([\s,]|$)/i.test(response.headers.get("Accept-Ranges") || "");
  }

  /* Warming: fetch audio files into the browser's HTTP cache before a press, so the <audio> element that plays
   * one later takes it from there (with the site's year-long cache rule, without asking the server again).
   * options: fetch(src, init) (null: no warming), connection() (navigator.connection or undefined), maxBytes
   * and busy() (optional; true holds near-viewport files back, used while audio plays). want(src, rank, owner)
   * queues a file of a card near the viewport (rank 0, prompts and inputs, before rank 1, outputs);
   * intent(src) a hovered output button's file, which goes first and may use the second slot; drop(owner)
   * forgets the queued files of a card that left; forget(src) a hovered file not yet started (its button was
   * hidden); resume() starts what busy() held back; now(src) fetches a
   * file a press is about to play, at once and whatever the slots, cap and connection (it is not a guess, and
   * its bytes are not counted). WARM_SLOTS fetches run at once, WARM_NEAR_SLOTS of them for cards near the
   * viewport, each file once per page load, and no guess starts once the bytes received reach maxBytes.
   * Failures are silent; no method throws. */
  function makeWarmer(options) {
    var started = {}; // src -> true once its fetch has started, whatever came of it
    var queue = []; // {src, rank, owner, near}
    var active = 0;
    var activeNear = 0;
    var bytes = 0;

    function queued(src) {
      for (var k = 0; k < queue.length; k++) {
        if (queue[k].src === src) {
          return queue[k];
        }
      }
      return null;
    }

    /* The next file to start: the first hovered one, else, while a near-viewport slot is free and nothing
     * holds them (`hold`), the near-viewport file of the lowest rank (the first queued among equals). */
    function next(hold) {
      var pick = -1;
      for (var k = 0; k < queue.length; k++) {
        if (!queue[k].near) {
          pick = k;
          break;
        }
        if (!hold && activeNear < WARM_NEAR_SLOTS && (pick < 0 || queue[k].rank < queue[pick].rank)) {
          pick = k;
        }
      }
      return pick < 0 ? null : queue.splice(pick, 1)[0];
    }

    function start(item) {
      started[item.src] = true;
      active += 1;
      activeNear += item.near ? 1 : 0;
      var settled = false;
      var done = function () {
        if (!settled) {
          settled = true;
          active -= 1;
          activeNear -= item.near ? 1 : 0;
          pump();
        }
      };
      try {
        options
          .fetch(item.src, { priority: item.pressed ? "high" : "low", credentials: "same-origin" })
          .then(function (response) {
            return response && response.ok ? response.arrayBuffer() : null;
          })
          .then(function (data) {
            bytes += !item.pressed && data && data.byteLength > 0 ? data.byteLength : 0;
          })
          .then(done, done);
      } catch (err) {
        done();
      }
    }

    function pump() {
      var hold = options.busy ? options.busy() : false;
      while (active < WARM_SLOTS && bytes < options.maxBytes) {
        var item = next(hold);
        if (!item) {
          return;
        }
        if (warmAllowed(options.connection(), item.near)) {
          start(item);
        }
      }
    }

    function guarded(action) {
      return function () {
        try {
          if (options.fetch) {
            action.apply(null, arguments);
          }
        } catch (err) {
          /* Warming is an extra: the page works without it. */
        }
      };
    }

    return {
      want: guarded(function (src, rank, owner) {
        if (!started[src] && !queued(src) && warmAllowed(options.connection(), true)) {
          queue.push({ src: src, rank: rank, owner: owner, near: true });
          pump();
        }
      }),
      intent: guarded(function (src) {
        if (started[src] || !warmAllowed(options.connection(), false)) {
          return;
        }
        var item = queued(src);
        if (item) {
          item.near = false;
        } else {
          queue.push({ src: src, rank: -1, owner: null, near: false });
        }
        pump();
      }),
      drop: guarded(function (owner) {
        queue = queue.filter(function (item) {
          return !(item.near && item.owner === owner);
        });
      }),
      forget: guarded(function (src) {
        queue = queue.filter(function (item) {
          return item.near || item.src !== src;
        });
      }),
      resume: guarded(function () {
        pump();
      }),
      now: guarded(function (src) {
        if (!started[src]) {
          queue = queue.filter(function (item) {
            return item.src !== src;
          });
          start({ src: src, rank: -1, owner: null, near: false, pressed: true });
        }
      })
    };
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      COLOUR_NOTE: COLOUR_NOTE,
      FINE_RATE: FINE_RATE,
      KEY_STEP: KEY_STEP,
      RANGE_NOTICE_IOS: RANGE_NOTICE_IOS,
      RANGE_NOTICE_MAC: RANGE_NOTICE_MAC,
      ROLE_PROPERTIES: ROLE_PROPERTIES,
      barHeights: barHeights,
      barRoles: barRoles,
      bufferPeaks: bufferPeaks,
      colourFor: colourFor,
      formatTime: formatTime,
      fullName: fullName,
      keyAction: keyAction,
      locate: locate,
      makeWarmer: makeWarmer,
      needsRanges: needsRanges,
      outputDetail: outputDetail,
      parseOutputs: parseOutputs,
      parsePeaks: parsePeaks,
      partStarts: partStarts,
      peakKey: peakKey,
      peaks: peaks,
      rangeNotice: rangeNotice,
      rangeSrc: rangeSrc,
      rangesMissing: rangesMissing,
      roleOf: roleOf,
      seekTarget: seekTarget,
      sliderState: sliderState,
      switchSpot: switchSpot,
      targetNote: targetNote,
      warmAllowed: warmAllowed
    };
  }
  if (typeof document === "undefined") {
    return;
  }

  /* ---- the page ------------------------------------------------------------------------------ */

  var BAR_STEP = 3; // CSS px per bar, gap included
  var BAR_GAP = 1;
  var MIN_BAR = 2; // CSS px, so silence still shows a line
  var MEDIA_EVENTS = ["error", "play", "pause", "ended", "timeupdate", "seeked", "loadedmetadata", "durationchange"];
  var MORE_INSIDE = ", contains the selected output"; // after "More (N)" in the toggle's name, see syncMore
  var AudioContextClass = window.AudioContext || window.webkitAudioContext;
  var sharedContext = null;
  var pagePeaks = window.hourglassPeaks && typeof window.hourglassPeaks === "object" ? window.hourglassPeaks : {};
  var canFetch = window.location.protocol !== "file:" && !!window.fetch && !!window.Promise;
  // Byte ranges for Safari (see the header): decided once. An element moves to its byte-range path only when the
  // player is about to use it (claim), so no other element of the page is touched; a page opened from disk keeps
  // every file where it is.
  var nav = window.navigator || {};
  var useRanges = window.location.protocol !== "file:" && needsRanges(nav.userAgent, nav.maxTouchPoints);
  var notice = rangeNotice(nav.userAgent, nav.maxTouchPoints); // null: no probe and no notice
  var probeSrc = null; // the page's first audio path: the file the probe asks for at its byte-range path
  // Three TTS pairs let a listener alternate clips without retaining every file ever visited.
  var MEDIA_LIMIT = 6;
  var recent = []; // least recently used first, only for elements created by the waveform player

  /* A moved element that fails to load its byte-range file (another host, a missing _redirects rule, a fault in the
   * Function) goes back to `original`, its audio/ path, once: it loads that file and, when it was playing or a
   * press had asked it to play, plays on from where it was. On the original URL recoverFlac can handle a
   * subsequent failed seek. */
  function fallBackOnError(media, original) {
    var resume = !media.paused;
    var at = media.currentTime;
    media.setAttribute("src", original);
    media.load();
    if (at > 0) {
      try {
        media.currentTime = at;
      } catch (err) {
        /* An older browser starts from 0. */
      }
    }
    if (resume) {
      var pending = media.play();
      if (pending && typeof pending.catch === "function") {
        pending.catch(function () {});
      }
    }
  }

  // Give a new or recycled element its final URL directly. Older pages have native players
  // already in the document: move each only once, before any metadata or playback.
  function claim(media, src) {
    if (src) {
      media.rangeClaimed = true;
      media.setAttribute("src", useRanges ? rangeSrc(src) : src);
    } else if (useRanges && !media.rangeClaimed) {
      media.rangeClaimed = true;
      var given = media.getAttribute("src");
      if (given && media.paused && media.readyState === 0 && rangeSrc(given) !== given) {
        media.setAttribute("src", rangeSrc(given));
      }
    }
  }

  /* pause() only on an element that plays: in Safari, pause() on an element that has never loaded starts its media
   * resource selection (see main.js). */
  function halt(media) {
    if (media && !media.paused) {
      media.pause();
    }
  }

  if (useRanges) {
    var elements = document.getElementsByTagName("noscript");
    if (!elements.length) {
      elements = document.getElementsByTagName("audio");
    }
    for (var e = 0; e < elements.length && probeSrc === null; e++) {
      var given = elements[e].getAttribute("data-src") || elements[e].getAttribute("src");
      if (given && rangeSrc(given) !== given) {
        probeSrc = given; // read only: the element itself is left alone
      }
    }
  }
  var connection = function () {
    return window.navigator ? window.navigator.connection : undefined;
  };
  /* Whether an <audio> element of the page plays (or waits for data to play): its download, and the next
   * part's, keep the link; near-viewport warming waits. */
  var playingAny = function () {
    var all = document.getElementsByTagName("audio");
    for (var i = 0; i < all.length; i++) {
      if (!all[i].paused) {
        return true;
      }
    }
    return false;
  };
  var warmer = makeWarmer({
    fetch: canFetch
      ? function (src, init) {
          return window.fetch(src, init);
        }
      : null,
    connection: connection,
    maxBytes: WARM_BYTES,
    busy: playingAny
  });
  // Playback stopped: go on with near-viewport warming a moment later (a part that ended starts the next one).
  ["pause", "ended"].forEach(function (name) {
    document.addEventListener(
      name,
      function (event) {
        if (event.target && event.target.tagName === "AUDIO") {
          window.setTimeout(warmer.resume, WARM_RESUME_MS);
        }
      },
      true
    );
  });

  /* The waveform of `src` from static/peaks.js, or null. */
  function peaksOf(src) {
    var key = peakKey(src);
    return Object.prototype.hasOwnProperty.call(pagePeaks, key) ? parsePeaks(pagePeaks[key]) : null;
  }

  /* Whether `node` is in the tab pane shown now (or in no tab pane). */
  function inShownPane(node) {
    var pane = node.parentNode;
    while (pane && !(pane.classList && pane.classList.contains("tab-pane"))) {
      pane = pane.parentNode;
    }
    return !pane || pane.classList.contains("active");
  }

  var moreRows = 0; // third rows built so far: each gets the id mp-more-<n> for its toggle's aria-controls
  var handles = []; // one per built player, in page order: what the keyboard section acts on (see setUp's end)
  var activePlayer = null; // owns playback, including the gap between a prompt and its output

  function audioContext() {
    if (sharedContext === null) {
      sharedContext = new AudioContextClass();
    }
    return sharedContext;
  }

  function decode(src, keepRate) {
    return window
      .fetch(src)
      .then(function (response) {
        if (!response.ok) {
          throw new Error("HTTP " + response.status);
        }
        return response.arrayBuffer();
      })
      .then(function (data) {
        return new Promise(function (resolve, reject) {
          var context;
          if (keepRate && window.OfflineAudioContext && data.byteLength >= 42) {
            var header = new DataView(data);
            if (header.getUint32(0) === 0x664c6143) { // fLaC
              // The FLAC STREAMINFO sample rate occupies the first 20 bits at byte 18.
              context = new window.OfflineAudioContext(1, 1, header.getUint32(18) >>> 12);
            }
          }
          var pending = (context || audioContext()).decodeAudioData(data, resolve, reject);
          if (pending && typeof pending.catch === "function") {
            pending.catch(reject);
          }
        });
      });
  }

  /* Chrome can stop its FLAC demuxer permanently on a seek near the end, even with every byte
   * buffered. Decode the whole clip once and seek in uncompressed PCM on the same media element. */
  function wavUrl(buffer) {
    var channels = buffer.numberOfChannels;
    var size = buffer.length * channels * 2;
    var bytes = new ArrayBuffer(44 + size);
    var view = new DataView(bytes);
    view.setUint32(0, 0x52494646); // RIFF
    view.setUint32(4, size + 36, true);
    view.setUint32(8, 0x57415645); // WAVE
    view.setUint32(12, 0x666d7420); // fmt
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, channels, true);
    view.setUint32(24, buffer.sampleRate, true);
    view.setUint32(28, buffer.sampleRate * channels * 2, true);
    view.setUint16(32, channels * 2, true);
    view.setUint16(34, 16, true);
    view.setUint32(36, 0x64617461); // data
    view.setUint32(40, size, true);
    for (var c = 0; c < channels; c++) {
      var samples = buffer.getChannelData(c);
      for (var i = 0; i < samples.length; i++) {
        var pcm = Math.max(-32768, Math.min(32767, Math.round(samples[i] * 32768)));
        view.setInt16(44 + 2 * (i * channels + c), pcm, true);
      }
    }
    return window.URL.createObjectURL(new window.Blob([bytes], { type: "audio/wav" }));
  }

  function readColours() {
    var style = window.getComputedStyle(document.documentElement);
    var colours = {};
    for (var role in ROLE_PROPERTIES) {
      if (Object.prototype.hasOwnProperty.call(ROLE_PROPERTIES, role)) {
        colours[role] = style.getPropertyValue(ROLE_PROPERTIES[role]).trim();
        if (!colours[role]) {
          return null;
        }
      }
    }
    return colours;
  }

  function make(tag, className) {
    var node = document.createElement(tag);
    node.className = className;
    return node;
  }

  /* Find the inert slot for this file, or a live element on a page with the older markup. */
  function findAudio(scope, src) {
    var slots = scope.getElementsByTagName("noscript");
    for (var s = 0; s < slots.length; s++) {
      if (slots[s].getAttribute("data-src") === src) {
        return slots[s];
      }
    }
    var all = scope.getElementsByTagName("audio");
    var moved = rangeSrc(src);
    for (var i = 0; i < all.length; i++) {
      var given = all[i].getAttribute("src");
      if (given === src || (useRanges && given === moved)) {
        return all[i];
      }
    }
    return null;
  }

  /* The notice `text`, before the first tab pane (inside the tab content, so it shows on every tab). */
  function showRangeNotice(text) {
    var pane = document.body ? document.body.querySelector(".tab-pane") : null;
    if (!pane || !pane.parentNode) {
      return;
    }
    var note = make("p", "range-notice");
    note.setAttribute("role", "status");
    note.textContent = text;
    pane.parentNode.insertBefore(note, pane);
  }

  /* The probe (see the header): one HEAD request, never from a cache, for `src` at its byte-range path; an ok
   * answer without the Function's marker shows `text`. */
  function probeRanges(src, text) {
    try {
      window
        .fetch(rangeSrc(src), { method: "HEAD", cache: "no-store", credentials: "same-origin" })
        .then(
          function (response) {
            if (rangesMissing(response)) {
              showRangeNotice(text);
            }
          },
          function () {
            /* A failed request says nothing about the quota. */
          }
        )
        .catch(function () {});
    } catch (err) {
      /* The page works without the probe. */
    }
  }

  /* The card that holds `container` (its ground truth and baselines sit beside the players block). */
  function cardOf(container) {
    var node = container.parentNode;
    while (node && !(node.classList && node.classList.contains("sample"))) {
      node = node.parentNode;
    }
    return node || container.parentNode || container;
  }

  /* What to hide for a part: its whole .player block when that holds only a label and the element, else the element. */
  function hideTarget(media) {
    var block = media.parentNode;
    var bare = block.classList.contains("player") && !block.querySelector(".prompt-text, .source");
    return bare ? block : media;
  }

  function labelOf(media) {
    var label = media.parentNode.querySelector(".player-label");
    return label ? label.textContent.trim() : "";
  }

  /* Add COLOUR_NOTE to the tab pane that holds `container`, under its lead, once per pane. */
  function addColourNote(container) {
    var pane = container.parentNode;
    while (pane && !(pane.classList && pane.classList.contains("tab-pane"))) {
      pane = pane.parentNode;
    }
    if (!pane || pane.querySelector(".tab-note")) {
      return;
    }
    var note = make("p", "tab-note");
    note.textContent = COLOUR_NOTE;
    var lead = pane.querySelector(".tab-lead");
    if (lead && lead.parentNode === pane) {
      pane.insertBefore(note, lead.nextSibling);
    } else {
      pane.insertBefore(note, pane.firstChild);
    }
  }

  /* The legend: a swatch, a name and the sample rate (muted, empty without one) per part; returns the box and,
   * per part, the swatch, the name text and the rate element. */
  function legend(parts) {
    var box = make("div", "mp-legend");
    var keys = parts.map(function (part) {
      var key = make("span", "mp-key");
      var swatch = make("span", "mp-swatch mp-swatch-" + part.role);
      swatch.setAttribute("aria-hidden", "true");
      var text = document.createTextNode(part.label);
      var rate = make("span", "mp-rate");
      rate.textContent = rateText(part);
      key.appendChild(swatch);
      key.appendChild(text);
      key.appendChild(rate);
      box.appendChild(key);
      return { swatch: swatch, text: text, rate: rate };
    });
    return { box: box, keys: keys };
  }

  /* The legend's rate text of a part: " (24 kHz)", or "" without a rate. */
  function rateText(part) {
    return part.rate ? " (" + part.rate + ")" : "";
  }

  /* A part of the player: a file slot with an optional live <audio> element; `output`, for an output, its
   * data-outputs entry (its row and sample rate). A part with a waveform in static/peaks.js starts done. */
  function partFor(slot, src, role, label, key, output) {
    var part = {
      slot: slot,
      media: slot.tagName === "AUDIO" ? slot : null,
      offset: 0, // saved playhead while another clip uses the element
      src: src,
      role: role,
      label: label,
      key: key,
      tier: (output && output.tier) || "main",
      rate: (output && output.rate) || "",
      decoded: 0, // duration of the decoded file, or from static/peaks.js
      known: 0, // the element's duration, remembered across a reload
      fine: null, // waveform peaks, FINE_RATE per second, once decoded or from static/peaks.js
      state: "idle", // idle | decoding | done | failed (then flat bars, durations from metadata)
      fetched: false, // fetched for decoding (which also puts it in the HTTP cache)
      recovering: false, // decoding a local copy after a failed FLAC seek
      primed: false // load() called inside a press, so a phone lets it start on its own later
    };
    var known = peaksOf(src);
    if (known) {
      part.decoded = known.duration;
      part.fine = known.fine;
      part.state = "done";
    }
    return part;
  }

  /* The outputs a TTS players block offers after the prompt, each found on the card and none of them the
   * prompt's element; ours alone when the block lists none (a page from before the choice). */
  function outputsOf(container, card, oursSrc, promptMedia) {
    var listed = parseOutputs(container.getAttribute("data-outputs"));
    var candidates = listed && listed.length ? listed : [{ key: "ours", label: "", src: oursSrc, kind: "ours" }];
    var out = [];
    candidates.forEach(function (o) {
      var media = findAudio(card, o.src);
      var taken = media === promptMedia || out.some(function (p) { return p.slot === media; });
      if (media && !taken) {
        out.push(partFor(media, o.src, roleOf(o.kind), o.label || labelOf(media), o.key, o));
      }
    });
    return out;
  }

  /* Build the player in `container` over `input` (the prompt or the ASR input) and, for a TTS card, the first
   * of `outputs` (ours); false leaves the card as it is. */
  function setUp(container, input, outputs, colours, observer, resizer) {
    if (!input) {
      return false;
    }
    var parts = outputs.length ? [input, outputs[0]] : [input];
    var several = parts.length > 1;
    if (several && parts.some(function (p) { return !p.label; })) {
      return false;
    }
    var names;
    var playLabel;
    var group = several ? container.querySelector(".mp-choices") : null;
    var buttons = [];
    var rowOf = []; // per button in `buttons`: its row (tier)
    var srcOf = []; // per button in `buttons`: its output's file
    var pickOf = []; // per button in `buttons`: its click's choice of output, which a key takes too
    var more = null; // the More toggle and the third row it shows: {toggle, row, label}
    var current = 0; // the part that plays, or plays next
    var fine = null; // waveform peaks of all parts in order, FINE_RATE per second
    var loading = false;
    var frame = 0;
    var shown = { on: null, text: null, seekable: null, slider: null };
    var heights = { bars: -1, fine: undefined, values: null }; // bar heights of the last draw
    var canDecode = !(window.location.protocol === "file:" || !window.fetch || !window.Promise || !AudioContextClass);

    var root = make("div", "mp");
    root.setAttribute("role", "group");
    var row = make("div", "mp-row");
    var button = make("button", "mp-play");
    button.type = "button";
    var icon = make("span", "mp-icon");
    icon.setAttribute("aria-hidden", "true");
    button.appendChild(icon);
    var canvas = make("canvas", "mp-wave");
    canvas.setAttribute("role", "slider");
    canvas.setAttribute("tabindex", "0");
    canvas.setAttribute("aria-label", "Seek");
    canvas.setAttribute("aria-valuemin", "0");
    var time = make("span", "mp-time");
    row.appendChild(button);
    row.appendChild(canvas);
    row.appendChild(time);
    root.appendChild(row);
    var legendKeys = null; // per part: its legend swatch and label text
    if (several) {
      var box = legend(parts);
      root.appendChild(box.box);
      legendKeys = box.keys;
    }
    var ctx = canvas.getContext ? canvas.getContext("2d") : null;
    if (!ctx) {
      return false;
    }
    // The card's PROMPT and TARGET lines (see the file comment); none on an ASR card or a page without them.
    var texts = several ? cardOf(container).querySelector(".card-texts") : null;
    var targetDot = texts && texts.querySelector(".field-dot-target");
    var targetNoteText = texts && texts.querySelector(".field-note-target");

    /* The TARGET line follows the chosen output: its dot takes the output's colour, its description says what it is. */
    function labelTarget() {
      if (targetDot) {
        targetDot.className = "field-dot field-dot-target field-dot-" + parts[1].role;
      }
      if (targetNoteText) {
        targetNoteText.textContent = targetNote(parts[1].role);
      }
    }

    /* The names and labels that follow the chosen output; the play button's label is set by the next refresh. */
    function rename() {
      names = parts.map(fullName);
      playLabel = several ? "Play: " + names.join(", then ") : "Play";
      root.setAttribute("aria-label", several ? names.join(", then ") : "Input audio");
      shown.on = null;
    }
    rename();

    function indexOfMedia(media) {
      for (var k = 0; k < parts.length; k++) {
        if (parts[k].media === media) {
          return k;
        }
      }
      return -1;
    }

    /* Keep the waveform's time scale. Safari revises its FLAC duration as it buffers and seeks. */
    function durationOf(part) {
      if (part.decoded) {
        return part.decoded;
      }
      if (part.media && isDuration(part.media.duration)) {
        part.known = part.media.duration;
      }
      return part.known;
    }

    function durations() {
      return parts.map(durationOf);
    }

    function playing() {
      return parts.some(function (p) { return p.media && !p.media.paused; });
    }

    /* A part other than the last has just ended: its ended handler starts the next one. The pause event
     * that comes first (the element's `ended` is already true then) must not show the player as paused. */
    function atChainPoint() {
      var media = parts[current].media;
      return activePlayer === handle && current < parts.length - 1 && !!media && media.ended;
    }

    function running() {
      return playing() || atChainPoint() || (activePlayer === handle && parts[current].recovering);
    }

    function elapsed(lengths) {
      var before = 0;
      for (var k = 0; k < current; k++) {
        before += lengths[k] || 0;
      }
      var media = parts[current].media;
      var length = lengths[current];
      var position = media ? media.currentTime : parts[current].offset;
      return before + (length && ((media && media.ended) || position > length) ? length : position);
    }

    function rewind(part) {
      part.offset = 0;
      if (part.media) {
        setTime(part.media, 0);
      }
    }

    function setTime(media, seconds) {
      try {
        media.currentTime = seconds;
      } catch (err) {
        /* No metadata yet in an older browser: the element starts from 0. */
      }
    }

    function start(media) {
      // Stop the old sample now. Its play or ended event may still be queued.
      if (activePlayer && activePlayer !== handle) {
        activePlayer.stop();
      }
      activePlayer = handle;
      if (parts[current].recovering) {
        refresh(); // the decode will pick up the latest playback request
        return;
      }
      claim(media);
      if (media.error) {
        // A previous fetch or decode failed. A fresh press can retry after the network returns.
        var at = media.currentTime;
        media.load();
        setTime(media, at);
      }
      var pending = media.play();
      if (pending && typeof pending.catch === "function") {
        pending.catch(refresh); // refused (for example outside a tap on a phone): show paused
      }
    }

    function recoverFlac(part) {
      var media = part.media;
      // The byte-range URL has its own fallback to the original file. Never retry a failed blob.
      if (!media.error || part.recovering || media.getAttribute("src") !== part.src ||
          !/\.flac$/i.test(peakKey(part.src)) || !canDecode || !window.URL || !window.URL.createObjectURL) {
        return;
      }
      part.recovering = true;
      var listener = part.listener; // changes even if the same element returns to this clip
      halt(media);
      refresh();
      decode(part.src, true).then(wavUrl).then(function (url) {
        if (part.listener !== listener) {
          window.URL.revokeObjectURL(url);
          return;
        }
        // A pause, a different seek, a sample change or a tab switch may have happened during decode.
        var resume = activePlayer === handle && parts[current] === part;
        var at = media.currentTime;
        part.recovering = false;
        media.setAttribute("data-audio-src", part.src);
        media.setAttribute("src", url);
        media.load();
        setTime(media, at);
        if (resume) {
          start(media);
        }
        refresh();
      }, function () {
        if (part.listener !== listener) {
          return;
        }
        part.recovering = false;
        if (activePlayer === handle && parts[current] === part) {
          activePlayer = null;
        }
        refresh();
      });
    }

    function draw(lengths, starts, played) {
      var width = canvas.clientWidth;
      var height = canvas.clientHeight;
      if (!width || !height) {
        return; // in a hidden tab; the resize observer draws again when it is shown
      }
      var ratio = window.devicePixelRatio || 1;
      var w = Math.round(width * ratio);
      var h = Math.round(height * ratio);
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      ctx.clearRect(0, 0, width, height);
      var bars = Math.max(1, Math.floor(width / BAR_STEP));
      var step = width / bars;
      var source = starts === null ? null : fine;
      if (heights.bars !== bars || heights.fine !== source) {
        heights = { bars: bars, fine: source, values: barHeights(source, bars) }; // on a resize, decode or switch only
      }
      var roles = parts.map(function (p) { return p.role; });
      var colourRoles = barRoles(bars, played, starts, roles);
      for (var b = 0; b < bars; b++) {
        var barHeight = Math.max(MIN_BAR, heights.values[b] * height);
        ctx.fillStyle = colours[colourRoles[b]];
        ctx.fillRect(b * step, (height - barHeight) / 2, Math.max(1, step - BAR_GAP), barHeight);
      }
      if (starts !== null) {
        ctx.fillStyle = colours.divider;
        for (var s = 1; s < starts.length; s++) {
          ctx.fillRect(Math.round(starts[s] * width), 0, 1, height);
        }
      }
    }

    function refresh() {
      var on = running();
      var lengths = durations();
      var starts = partStarts(lengths);
      var total = totalOf(lengths);
      var now = elapsed(lengths);
      if (shown.on !== on) {
        shown.on = on;
        button.setAttribute("aria-label", on ? "Pause" : playLabel);
        root.classList.toggle("is-playing", on);
      }
      var text = formatTime(now) + " / " + formatTime(total);
      if (shown.text !== text) {
        shown.text = text;
        time.textContent = text;
      }
      if (shown.seekable !== (starts !== null)) {
        shown.seekable = starts !== null;
        canvas.classList.toggle("is-seekable", shown.seekable);
      }
      var slider = sliderState(now, lengths, current, names);
      var sliderKey = slider.max + "|" + slider.now + "|" + slider.text;
      if (shown.slider !== sliderKey) {
        shown.slider = sliderKey;
        canvas.setAttribute("aria-valuemax", String(slider.max));
        canvas.setAttribute("aria-valuenow", String(slider.now));
        canvas.setAttribute("aria-valuetext", slider.text);
      }
      draw(lengths, starts, starts === null ? 0 : now / total);
      if (on && !frame) {
        frame = window.requestAnimationFrame(function () {
          frame = 0;
          refresh();
        });
      }
    }

    /* The waveform of the current parts, once each is decoded; flat bars until then or if one failed. */
    function showWave() {
      var all = [];
      for (var k = 0; k < parts.length; k++) {
        if (!parts[k].fine) {
          all = null;
          break;
        }
        all = all.concat(parts[k].fine);
      }
      fine = all;
      refresh();
    }

    /* Without a waveform for `part`: let its element fetch its metadata, for the duration. load() rewinds the
     * element, so a position set before (by a choice of output) is set again; before metadata it is kept as
     * the element's start position. */
    function useMetadata(part) {
      part.state = "failed";
      mediaFor(part);
      if (part.media.preload === "none") {
        part.media.preload = "metadata";
        if (part.media.readyState === 0 && part.media.paused) {
          var at = part.media.currentTime;
          claim(part.media);
          part.media.load();
          if (at > 0) {
            setTime(part.media, at);
          }
        }
      }
      showWave();
    }

    /* Once the chosen output's length is known (decode or metadata): a paused position past its end, carried
     * from a longer output before the length was known, moves to the end. (Playing, the element's own seek to
     * that position clamps it once it has metadata.) */
    function clampOutput(part) {
      var length = durationOf(part);
      if (part === parts[1] && part.media && part.media.paused && isDuration(length) && part.media.currentTime > length) {
        setTime(part.media, length);
      }
    }

    /* Decode `part` once; its peaks are kept even if the output is changed before the decode ends. */
    function decodePart(part) {
      if (part.state !== "idle") {
        return;
      }
      if (!canDecode) {
        useMetadata(part);
        return;
      }
      part.state = "decoding";
      part.fetched = true;
      decode(part.src).then(
        function (buffer) {
          part.decoded = buffer.duration;
          part.fine = bufferPeaks(buffer, FINE_RATE);
          part.state = "done";
          clampOutput(part);
          showWave();
        },
        function () {
          useMetadata(part);
        }
      );
    }

    /* Fetch and decode the parts without a waveform from static/peaks.js, once: when play is pressed, an output
     * is chosen or, where warming is allowed, the card comes near the viewport. */
    function load() {
      if (loading) {
        return;
      }
      loading = true;
      parts.forEach(decodePart);
    }

    /* The card came near the viewport (`isNear`) or left it. Near, in the tab shown and where warming is
     * allowed: decode what has no waveform yet (which fetches it) and warm the prompt (or input) and the
     * output not fetched that way. Away: drop its warming that has not started. */
    function near(isNear) {
      if (!isNear) {
        warmer.drop(container);
        return;
      }
      if (!inShownPane(container) || !warmAllowed(connection(), true)) {
        return;
      }
      load();
      parts.forEach(function (part, rank) {
        if (!part.fetched) {
          warmer.want(part.src, rank, container);
        }
      });
    }

    function atEnd(index) {
      var media = parts[index].media;
      var length = durationOf(parts[index]);
      var position = media ? media.currentTime : parts[index].offset;
      return (media && media.ended) || (length > 0 && position >= length - 0.01);
    }

    /* Inside a press: load the later parts not loaded yet, so a phone browser lets them start on their own.
     * Each buffers in full while the earlier parts play (preload "auto", set after `claim` so its src change
     * starts no fetch of its own): otherwise it would fetch nothing until the prompt ends, and the output would
     * start after a break, longest where media loads skip the warmed HTTP cache (Safari). */
    function prime() {
      for (var k = current + 1; k < parts.length; k++) {
        if (!parts[k].primed) {
          parts[k].primed = true;
          claim(mediaFor(parts[k]));
          parts[k].media.preload = "auto";
          parts[k].media.load();
        }
      }
    }

    /* Inside a press: fetch the parts from `from` on that no fetch has asked for yet, before their <audio>
     * elements do. A host that answers a Range request with the whole file (Pages does) leaves an element that
     * fetched its own file unable to seek; one that reads the file from the HTTP cache can. */
    function fetchFirst(from) {
      for (var k = from; k < parts.length; k++) {
        if (!parts[k].fetched) {
          warmer.now(parts[k].src);
        }
      }
    }

    function toggle() {
      if (running()) {
        handle.stop();
        return;
      }
      load();
      if (current === parts.length - 1 && atEnd(current)) {
        current = 0; // played to the end: start again from the first part
        parts.forEach(rewind);
      }
      fetchFirst(current);
      prime();
      start(mediaFor(parts[current]));
    }

    /* Pointer seeks carry playback between samples. Keyboard seeks only affect this player. */
    function seekTo(fraction, transfer) {
      var lengths = durations();
      if (partStarts(lengths) === null) {
        load();
        return;
      }
      var spot = locate(fraction, lengths);
      var resume = running();
      if (transfer && activePlayer && activePlayer !== handle && activePlayer.playing()) {
        activePlayer.stop();
        resume = true;
      }
      resume = resume && fraction < 1;
      parts.forEach(function (p, k) {
        if (k !== spot.part) {
          halt(p.media);
          if (!p.media || p.media.currentTime !== 0) {
            rewind(p);
          }
        }
      });
      current = spot.part;
      var target = mediaFor(parts[current]);
      if (resume) {
        fetchFirst(current);
        prime();
      } else {
        if (activePlayer === handle) {
          activePlayer = null;
        }
        halt(target);
      }
      claim(target); // before the seek: moving it later would start it from 0
      setTime(target, spot.time);
      if (resume && target.paused) {
        start(target);
      }
      refresh();
    }

    /* Move `seconds` from the position (clamped to the whole), as the slider's arrows do; before the durations are
     * known, load them instead. */
    function seekBy(seconds) {
      var lengths = durations();
      var total = totalOf(lengths);
      if (!(total > 0)) {
        load();
        return;
      }
      var to = elapsed(lengths) + seconds;
      seekTo((to < 0 ? 0 : to > total ? total : to) / total);
    }

    /* The More toggle's state: whether its row shows, and, while it is hidden with the chosen output in it,
     * the pressed look and a name that says so. */
    function syncMore() {
      if (!more) {
        return;
      }
      var open = !more.row.hasAttribute("hidden");
      var inside = !open && parts[1].tier === "more";
      more.toggle.setAttribute("aria-expanded", open ? "true" : "false");
      more.toggle.classList.toggle("mp-more-selected", inside);
      more.toggle.setAttribute("aria-label", inside ? more.label + MORE_INSIDE : more.label);
    }

    /* A press on the More toggle: show its row, or hide it (focus on one of its buttons moves to the toggle;
     * a hovered file of one of its buttons that has not started yet is not warmed). */
    function flipMore() {
      if (more.row.hasAttribute("hidden")) {
        more.row.removeAttribute("hidden");
      } else {
        if (more.row.contains(document.activeElement)) {
          more.toggle.focus();
        }
        more.row.setAttribute("hidden", "");
        buttons.forEach(function (b, k) {
          if (rowOf[k] === "more") {
            warmer.forget(srcOf[k]);
          }
        });
      }
      syncMore();
    }

    /* An output button hovered, focused or touched: warm its file, unless the button is in a hidden row (the
     * third row behind the More toggle), which no pointer or focus should reach. */
    function warmIntent(pill, src) {
      if (!(pill.parentNode && pill.parentNode.hasAttribute("hidden"))) {
        warmer.intent(src);
      }
    }

    /* After a press on an output button (by mouse, or by Enter or Space on one reached with Tab): this is the card the
     * page's keys act on. Focus stays where the browser leaves it. */
    function pressedOutput() {
      remember(handle);
    }

    /* Make `next` the output after the prompt (see the file comment), from a press on its button. */
    function choose(next, chosen) {
      var previous = parts[1];
      if (next === previous) {
        return;
      }
      var on = running();
      // Played to the end: the player starts over, so the next press plays the prompt, then the new output.
      var finished = !on && current === parts.length - 1 && atEnd(current);
      var length = durationOf(next);
      var media = parts[current].media;
      var position = media ? media.currentTime : parts[current].offset;
      var spot = finished ? { part: 0, time: 0 } : switchSpot({ part: current, time: position }, length);
      parts[1] = next;
      // Fetch it before its element plays it (see fetchFirst): decoding fetches a part without a waveform.
      if (loading) {
        decodePart(next);
      } else {
        load();
      }
      fetchFirst(1);
      if (spot.part === 0) {
        if (finished) {
          current = 0;
          rewind(parts[0]);
          rewind(previous);
        }
        halt(previous.media);
        halt(next.media); // started from its own native player while the player was paused in the prompt
        if (on) {
          prime(); // inside this press, so the chained start is allowed on a phone
        }
      } else {
        var resume = on && !(isDuration(length) && spot.time >= length);
        halt(previous.media);
        rewind(previous);
        halt(next.media);
        claim(mediaFor(next)); // before the seek: moving it later would start it from 0
        setTime(next.media, spot.time);
        if (resume) {
          start(next.media);
        }
      }
      legendKeys[1].swatch.className = "mp-swatch mp-swatch-" + next.role;
      legendKeys[1].text.textContent = next.label;
      legendKeys[1].rate.textContent = rateText(next);
      labelTarget();
      buttons.forEach(function (b) {
        b.setAttribute("aria-pressed", b === chosen ? "true" : "false");
      });
      syncMore();
      rename();
      showWave();
      try {
        var detail = outputDetail(next.src, next.key);
        container.dispatchEvent(new window.CustomEvent("hg:output", { bubbles: true, detail: detail }));
      } catch (err) {
        /* No CustomEvent: the choice works without the event. */
      }
    }

    button.addEventListener("click", toggle);
    // A press makes this the card the page's keys act on (focus stays where the browser leaves it).
    button.addEventListener("click", function () {
      remember(handle);
    });

    canvas.addEventListener("click", function (event) {
      var box = canvas.getBoundingClientRect();
      remember(handle);
      seekTo((event.clientX - box.left) / box.width, true);
    });
    // A mouse press seeks (on click) but does not focus the slider, so the page's keys keep meaning the card;
    // Tab still reaches it.
    canvas.addEventListener("mousedown", function (event) {
      event.preventDefault();
    });

    canvas.addEventListener("keydown", function (event) {
      if (event.key === " " || event.key === "Enter") {
        event.preventDefault();
        toggle();
        return;
      }
      var lengths = durations();
      var total = totalOf(lengths);
      var to = seekTarget(event.key, elapsed(lengths), total);
      if (to === null) {
        return;
      }
      event.preventDefault(); // arrows, Home and End would scroll the page
      if (!(total > 0)) {
        load();
        return;
      }
      seekTo(to / total);
    });

    // The output buttons: one per output found on the card, the rest hidden; shown only with a choice to make.
    if (group) {
      var all = group.querySelectorAll(".mp-choice");
      for (var b = 0; b < all.length; b++) {
        var target = null;
        for (var o = 0; o < outputs.length; o++) {
          if (outputs[o].key === all[b].getAttribute("data-output")) {
            target = outputs[o];
          }
        }
        if (target) {
          buttons.push(all[b]);
          rowOf.push(target.tier);
          srcOf.push(target.src);
          if (target.role === "ours" || target.role === "truth") {
            all[b].classList.add("mp-choice-" + target.role); // emphasised even when not pressed
          }
          var pick = choose.bind(null, target, all[b]);
          pickOf.push(pick);
          all[b].addEventListener("click", pick);
          all[b].addEventListener("click", pressedOutput);
          for (var w = 0; w < WARM_EVENTS.length; w++) {
            all[b].addEventListener(WARM_EVENTS[w], warmIntent.bind(null, all[b], target.src), { passive: true });
          }
        } else {
          all[b].setAttribute("hidden", "");
        }
      }
    }

    // Build done: show the player and hide the natives it stands for; any error puts the natives back.
    try {
      container.insertBefore(root, container.firstChild);
      container.classList.add("mp-ready");
      parts.forEach(function (p) {
        hideTarget(p.slot).classList.add("mp-native");
      });
      if (group && buttons.length > 1) {
        container.classList.add("mp-has-choices"); // style.css then hides the card's baselines block
        // One row per tier that has a button (ours and the ground truth, strong baselines, the others), in
        // order: the reading and tab order stay the buttons' order. The group stays the one named group.
        var lines = {};
        TIERS.forEach(function (tier) {
          var line = null;
          buttons.forEach(function (button, k) {
            if (rowOf[k] === tier) {
              line = line || group.appendChild(make("div", "mp-choice-row"));
              line.appendChild(button);
            }
          });
          lines[tier] = line;
        });
        // The third row hides behind the More toggle, last in the row before it, once the toggle is wired.
        if (lines.more) {
          var label = "More (" + lines.more.children.length + ")";
          var toggleButton = make("button", "mp-more");
          toggleButton.setAttribute("type", "button");
          toggleButton.textContent = label;
          var chevron = make("span", "mp-more-icon");
          chevron.setAttribute("aria-hidden", "true");
          toggleButton.appendChild(chevron);
          moreRows += 1;
          lines.more.setAttribute("id", "mp-more-" + moreRows);
          toggleButton.setAttribute("aria-controls", "mp-more-" + moreRows);
          toggleButton.addEventListener("click", flipMore);
          (lines.strong || lines.main).appendChild(toggleButton);
          more = { toggle: toggleButton, row: lines.more, label: label };
          lines.more.setAttribute("hidden", "");
          syncMore();
        }
        root.appendChild(group);
        group.removeAttribute("hidden");
      }
      if (texts) {
        labelTarget();
        texts.classList.add("mp-labelled"); // style.css then shows the PROMPT and TARGET dots
      }
      showWave(); // the waveform at once where static/peaks.js has every part, flat bars otherwise
    } catch (err) {
      if (root.parentNode) {
        root.parentNode.removeChild(root);
      }
      container.classList.remove("mp-ready");
      container.classList.remove("mp-has-choices");
      if (texts) {
        texts.classList.remove("mp-labelled");
      }
      parts.forEach(function (p) {
        hideTarget(p.slot).classList.remove("mp-native");
      });
      return false;
    }

    // The output buttons shown, in row order (the order the eye reads and Tab walks); none on an ASR card.
    var choices = [];
    if (group && buttons.length > 1) {
      TIERS.forEach(function (tier) {
        buttons.forEach(function (pill, k) {
          if (rowOf[k] === tier) {
            choices.push(pill);
          }
        });
      });
    }
    // What the keyboard section acts on: this card's own press paths, and nothing of any other card.
    var handle = {
      card: cardOf(container),
      playButton: button,
      toggle: toggle,
      playing: running,
      owns: function (part) { return parts.indexOf(part) >= 0; },
      // Stop playback, as on leaving the card: halt only pauses what plays.
      stop: function () {
        if (activePlayer === handle) {
          activePlayer = null;
        }
        [input].concat(outputs).forEach(function (part) {
          halt(part.media);
        });
        refresh();
      },
      choices: choices,
      pressedIndex: function () {
        for (var k = 0; k < choices.length; k++) {
          if (choices[k].getAttribute("aria-pressed") === "true") {
            return k;
          }
        }
        return -1;
      },
      // The i-th button's click path; a button in the hidden third row first opens it, as its toggle's press does.
      pick: function (i) {
        var pill = choices[i];
        if (more && more.row.contains(pill) && more.row.hasAttribute("hidden")) {
          flipMore();
        }
        pickOf[buttons.indexOf(pill)]();
      },
      seekBy: seekBy
    };

    // WebKit's play and seek costs grow with the number of live media elements. Reuse
    // inactive elements without touching the active pair or the pair being prepared.
    function mediaFor(part) {
      if (part.slot.tagName === "AUDIO") {
        return part.media; // existing native controls stay with their cards
      }
      var index = recent.indexOf(part);
      if (index >= 0) {
        recent.splice(index, 1);
      } else {
        var media;
        if (recent.length === MEDIA_LIMIT) {
          var victim = recent.findIndex(function (candidate) {
            return parts.indexOf(candidate) < 0 && (!activePlayer || !activePlayer.owns(candidate));
          });
          media = release(recent.splice(victim, 1)[0]);
        } else {
          media = document.createElement("audio");
          media.className = "mp-native";
        }
        media.preload = "none";
        media.setAttribute("aria-label", labelOf(part.slot) || "Input audio");
        part.media = media;
        listen(part);
        claim(media, part.src);
        part.slot.parentNode.insertBefore(media, part.slot);
        if (part.offset) {
          setTime(media, part.offset);
        }
      }
      recent.push(part);
      return part.media;
    }

    function release(part) {
      var media = part.media;
      part.offset = media.ended ? durationOf(part) : media.currentTime;
      MEDIA_EVENTS.forEach(function (name) {
        media.removeEventListener(name, part.listener);
      });
      halt(media);
      if (window.CustomEvent) {
        media.dispatchEvent(new window.CustomEvent("hg:release")); // flush pending events before the URL changes
      }
      if (media.hasAttribute("data-audio-src")) {
        window.URL.revokeObjectURL(media.getAttribute("src"));
        media.removeAttribute("data-audio-src");
      }
      part.media = null;
      part.listener = null;
      part.primed = false;
      part.recovering = false;
      return media;
    }

    function listen(part) {
      var media = part.media;
      part.listener = function (event) {
        var name = event.type;
        if (name === "error") {
          var moved = rangeSrc(part.src);
          if (useRanges && moved !== part.src && media.getAttribute("src") === moved) {
            fallBackOnError(media, part.src);
          } else {
            recoverFlac(part);
          }
          return;
        }
        var k = indexOfMedia(media);
        if (k < 0 || (name === "play" && media.paused)) {
          return;
        }
        if (name === "ended" && k === current && atChainPoint() && inShownPane(container)) {
          current = k + 1;
          var next = mediaFor(parts[current]);
          if (next.currentTime !== 0) {
            setTime(next, 0);
          }
          start(next);
        }
        if (name === "play") {
          current = k; // also covers playback started from a native control
          activePlayer = handle;
          remember(handle);
        }
        if (activePlayer === handle && k === current && media.paused && !media.error &&
            (name === "ended" || name === "pause") && !atChainPoint()) {
          activePlayer = null;
        }
        if (name === "loadedmetadata" || name === "durationchange") {
          clampOutput(parts[k]);
        }
        refresh();
      };
      MEDIA_EVENTS.forEach(function (name) {
        media.addEventListener(name, part.listener);
      });
    }
    [input].concat(outputs).forEach(function (part) {
      if (part.media) {
        listen(part);
      } else if (parts.indexOf(part) >= 0 || (group && buttons.length > 1)) {
        part.slot.mergedPlayer = true;
      }
    });
    if (observer) {
      observer.observe(container);
      container.mergedPlayerNear = near;
    }
    if (resizer) {
      resizer.observe(canvas);
      canvas.mergedPlayerRefresh = refresh;
    } else {
      window.addEventListener("resize", refresh);
    }
    if (several) {
      try {
        addColourNote(container);
      } catch (err) {
        /* The player works without the note. */
      }
    }
    handles.push(handle);
    return true;
  }

  var colours = readColours();
  if (!colours) {
    return; // no palette: keep the native players
  }
  var observer =
    "IntersectionObserver" in window
      ? new window.IntersectionObserver(
          function (entries) {
            entries.forEach(function (entry) {
              if (entry.target.mergedPlayerNear) {
                entry.target.mergedPlayerNear(entry.isIntersecting);
              }
            });
          },
          { rootMargin: "300px 0px" }
        )
      : null;
  var resizer =
    "ResizeObserver" in window
      ? new window.ResizeObserver(function (entries) {
          entries.forEach(function (entry) {
            if (entry.target.mergedPlayerRefresh) {
              entry.target.mergedPlayerRefresh();
            }
          });
        })
      : null;
  var containers = document.querySelectorAll("[data-prompt-src][data-ours-src], [data-input-src]");
  var built = 0;
  for (var c = 0; c < containers.length; c++) {
    var container = containers[c];
    try {
      if (container.hasAttribute("data-input-src")) {
        var src = container.getAttribute("data-input-src");
        var media = findAudio(container, src);
        if (setUp(container, media && partFor(media, src, "input", labelOf(media), "input"), [], colours, observer, resizer)) {
          built += 1;
        }
      } else {
        var promptSrc = container.getAttribute("data-prompt-src");
        var promptMedia = findAudio(container, promptSrc);
        var oursSrc = container.getAttribute("data-ours-src");
        var outputs = promptMedia ? outputsOf(container, cardOf(container), oursSrc, promptMedia) : [];
        if (outputs.length && outputs[0].src === oursSrc) {
          // Ours first, as data-ours-src names it; otherwise no player.
          if (setUp(container, partFor(promptMedia, promptSrc, "input", labelOf(promptMedia), "prompt"), outputs, colours, observer, resizer)) {
            built += 1;
          }
        }
      }
    } catch (err) {
      /* Leave this card's native players as they are. */
    }
  }
  if (useRanges && notice && probeSrc && built > 0 && canFetch) {
    probeRanges(probeSrc, notice);
  }

  /* ---- the keyboard (see the header) ------------------------------------------------------------ */

  var lastCard = null; // the handle of the card last pressed or played
  var live = null; // the polite live region that reads the label of an output chosen by a key
  var spaceTaken = false; // the last Space keydown ran an action, so its keyup is taken too (onKeyUp)
  var help = null; // the help dialog's layer (buildHelp), which dims the page around the list of keys
  var helpClose = null; // its Close button, the one control in it
  var helpFrom = null; // the element focused when it opened, focused again when it closes ...
  var helpFromBy = "keyboard"; // ... and how its focus had arrived
  // How focus moves now: "pointer" from a pointerdown on (mouse, pen or touch), "keyboard" from a Tab on (and for the
  // page's up and down arrows). Each focus records it as it arrives; with nothing recorded, the keyboard (native
  // activation stands). A mousedown alone (an assistive technology's click) changes nothing.
  var modality = "keyboard";
  var focusNode = null; // the element that last took focus ...
  var focusBy = "keyboard"; // ... and how its focus arrived
  var pointerOn = null; // the target of the last pointerdown, until a tab's click reads it (onTabClick)
  var moving = null; // the card a key move is still scrolling to (flying)
  var flightTimer = 0; // the timer that ends the flight FLIGHT_MS after the latest move
  var FLIGHT_MS = 1000; // longer than a smooth scroll from the page's top to its first card

  function remember(handle) {
    lastCard = handle;
  }

  /* How the focus of `node` arrived: "pointer" (a mouse press) or "keyboard" (Tab, the page's up and down arrows, or
   * not known). */
  function arrivedBy(node) {
    return node === focusNode ? focusBy : "keyboard";
  }

  /* The body's kb-mouse class marks focus a mouse press gave: style.css then draws no ring on it, which Chromium draws
   * as soon as any key goes down. Focus from Tab or from the page's up and down arrows shows its ring. */
  function markFocus() {
    document.body.classList.toggle("kb-mouse", focusBy === "pointer");
  }

  function onFocusIn(event) {
    focusNode = event.target;
    focusBy = modality;
    markFocus();
  }

  /* A Tab (with Shift or not): focus from now on arrives by keyboard. */
  function onTabKey(event) {
    if (event.key === "Tab") {
      modality = "keyboard";
    }
  }

  /* A pointerdown (capture phase, before the browser's own focus): focus from now on arrives by pointer. Only a real
   * mouse, pen or touch sends one; an assistive technology's click sends mousedown and click alone. */
  function onPointer(event) {
    modality = "pointer";
    pointerOn = event.target;
    endFlight();
  }

  /* A mousedown (capture phase; touch sends one too, before its click): a press anywhere in a card with a player makes
   * it the current card; focus outside that card leaves for the body, so the keys mean the pressed card. The page
   * focuses nothing here: a pressed button takes focus only as the browser gives it (Chrome, and Firefox outside
   * macOS, do; Safari does not). */
  function onPress(event) {
    var card = sampleOf(event.target);
    for (var k = 0; card && k < handles.length; k++) {
      if (handles[k].card === card) {
        remember(handles[k]);
        var active = document.activeElement;
        if (active && active !== document.body && !card.contains(active) && active.blur) {
          active.blur();
        }
        return;
      }
    }
  }

  /* A click on a tab after a pointerdown on it: Bootstrap has shown its pane (its click handler runs in the capture
   * phase and moves no focus); focus then leaves the tab, so the next up or down arrow moves cards instead of switching
   * tabs. A tab activated by keyboard or by an assistive technology (no pointerdown) keeps focus and its keys. */
  function onTabClick(event) {
    var tab = event.target;
    while (tab && !(tab.getAttribute && tab.getAttribute("role") === "tab")) {
      tab = tab.parentNode;
    }
    var pressed = tab && pointerOn && tab.contains(pointerOn);
    pointerOn = null;
    if (pressed && document.activeElement === tab) {
      tab.blur();
    }
  }

  /* Whether `node` is inside a player (.mp): its play button, waveform, output buttons and More toggle. */
  function inPlayer(node) {
    while (node && !(node.classList && node.classList.contains("mp"))) {
      node = node.parentNode;
    }
    return !!node;
  }

  /* The card (.sample) that holds `node`, or null. */
  function sampleOf(node) {
    while (node && !(node.classList && node.classList.contains("sample"))) {
      node = node.parentNode;
    }
    return node || null;
  }

  /* The handles of the cards in the tab pane shown, in page order. */
  function shownHandles() {
    return handles.filter(function (h) {
      return inShownPane(h.card);
    });
  }

  function viewportHeight() {
    return window.innerHeight || document.documentElement.clientHeight || 0;
  }

  /* Whether `handle`'s card is in view: a meaningful part of it shows, at least a third of the viewport's height or
   * half the card, whichever is less. A card peeking in by a few pixels at the top or the bottom is not in view. */
  function inView(handle) {
    var box = handle.card.getBoundingClientRect();
    var height = viewportHeight();
    var shows = Math.min(box.bottom, height) - Math.max(box.top, 0);
    return shows > 0 && shows >= Math.min(height / 3, box.height / 2);
  }

  /* The card the up or down arrow just moved to, while its smooth scroll is still on the way (null otherwise): it is
   * the current card until it shows, so a quick second press goes on from it rather than from the card still in
   * view. The flight ends when the card is seen in view, when focus leaves its play button, on any scroll or press
   * of the visitor's own (wheel, touch, pointer, a key the page leaves alone), and FLIGHT_MS after the move. (Leaving
   * the tab pane takes a press or moves focus, so a card in flight is always in the pane shown.) */
  function flying() {
    if (moving && (inView(moving) || document.activeElement !== moving.playButton)) {
      moving = null;
    }
    return moving;
  }

  function endFlight() {
    moving = null;
  }

  /* The handle the keys act on, in the tab pane shown, among the cards in view: the card that holds the focused
   * element; else the card last pressed or played; else the card nearest the middle of the viewport. Null when no
   * card is in view. A card scrolled out of view, or of a hidden pane, is never the one: after a scroll with the
   * wheel, the keys mean the card in view, not the one focused or pressed before. The card a key move is still
   * scrolling to comes first (flying). */
  function currentCard() {
    if (flying()) {
      return moving;
    }
    var shown = shownHandles();
    var k;
    var focused = sampleOf(document.activeElement);
    for (k = 0; focused && k < shown.length; k++) {
      if (shown[k].card === focused && inView(shown[k])) {
        return shown[k];
      }
    }
    if (lastCard && shown.indexOf(lastCard) >= 0 && inView(lastCard)) {
      return lastCard;
    }
    var middle = viewportHeight() / 2;
    var best = null;
    var distance = Infinity;
    for (k = 0; k < shown.length; k++) {
      var box = shown[k].card.getBoundingClientRect();
      var off = Math.abs((box.top + box.bottom) / 2 - middle);
      if (inView(shown[k]) && off < distance) {
        best = shown[k];
        distance = off;
      }
    }
    return best;
  }

  /* What keyAction needs to know of the element a key goes to. */
  function keyContext(target) {
    var tag = (target && target.tagName) || "";
    return {
      // Fields, selects, editable content and native media players have keys of their own.
      inText: /^(INPUT|TEXTAREA|SELECT|AUDIO|VIDEO)$/.test(tag) || !!(target && target.isContentEditable),
      onTab: !!(target && target.getAttribute && target.getAttribute("role") === "tab"),
      // A <summary> (the cards' "Show ..." lines) opens on Space like a button. A control outside the player keeps its
      // Space however it got focus; on a player's control, focus a mouse press gave leaves Space to the page, so keys
      // mean the same right after a press as before it.
      focusVisibleControl:
        /^(BUTTON|A|SUMMARY)$/.test(tag) && (arrivedBy(target) === "keyboard" || !inPlayer(target)),
      inWaveform: !!(target && target.classList && target.classList.contains("mp-wave")),
      helpOpen: helpOpen()
    };
  }

  function keyCap(text) {
    var cap = document.createElement("kbd");
    cap.textContent = text;
    return cap;
  }

  /* The hint line, right after the tab list; none on a page without one. */
  function buildHint() {
    var tabs = document.body.querySelector(".demo-tabs");
    if (!tabs || !tabs.parentNode) {
      return;
    }
    var hint = make("div", "kb-hint");
    hint.appendChild(document.createTextNode(KB_HINT[0]));
    hint.appendChild(keyCap(KB_HINT[1]));
    hint.appendChild(document.createTextNode(KB_HINT[2]));
    tabs.parentNode.insertBefore(hint, tabs.nextSibling);
  }

  /* A cell of the key column: each word a key cap but "+" and "to", spaced as written. */
  function keyCell(text) {
    var cell = document.createElement("td");
    text.split(" ").forEach(function (word, i) {
      if (i > 0) {
        cell.appendChild(document.createTextNode(" "));
      }
      cell.appendChild(word === "+" || word === "to" ? document.createTextNode(word) : keyCap(word));
    });
    return cell;
  }

  /* The help dialog, hidden, at the end of the body: a layer that dims the page (hidden or shown as a whole) around
   * the dialog itself, a panel (role=dialog, modal, labelled by its title) with the title, a table of the keys and a
   * Close button. */
  function buildHelp() {
    var dialog = make("div", "kb-dialog");
    dialog.setAttribute("hidden", "");
    var panel = make("div", "kb-panel");
    panel.setAttribute("role", "dialog");
    panel.setAttribute("aria-modal", "true");
    panel.setAttribute("aria-labelledby", "kb-title");
    var title = make("h2", "kb-title");
    title.setAttribute("id", "kb-title");
    title.textContent = KB_TITLE;
    var head = document.createElement("tr");
    KB_HEAD.forEach(function (name) {
      var cell = document.createElement("th");
      cell.setAttribute("scope", "col");
      cell.textContent = name;
      head.appendChild(cell);
    });
    var thead = document.createElement("thead");
    thead.appendChild(head);
    var tbody = document.createElement("tbody");
    KB_ROWS.forEach(function (entry) {
      var row = document.createElement("tr");
      var action = document.createElement("td");
      action.textContent = entry[1];
      row.appendChild(keyCell(entry[0]));
      row.appendChild(action);
      tbody.appendChild(row);
    });
    var table = make("table", "kb-table");
    table.appendChild(thead);
    table.appendChild(tbody);
    var close = make("button", "kb-close");
    close.setAttribute("type", "button");
    close.textContent = KB_CLOSE;
    close.addEventListener("click", closeHelp);
    panel.appendChild(title);
    panel.appendChild(table);
    panel.appendChild(close);
    dialog.appendChild(panel);
    document.body.appendChild(dialog);
    help = dialog;
    helpClose = close;
  }

  /* Whether the help dialog shows. */
  function helpOpen() {
    return !!help && !help.hasAttribute("hidden");
  }

  /* Show the dialog with focus on its Close button, remembering where focus was and how it had arrived. */
  function openHelp() {
    helpFrom = document.activeElement;
    helpFromBy = arrivedBy(helpFrom);
    help.removeAttribute("hidden");
    helpClose.focus();
  }

  /* Hide the dialog; focus goes back where it was, as it had arrived (a Tab inside the dialog changes nothing there),
   * without scrolling the page to it; to the body if it was there. */
  function closeHelp() {
    var back = helpFrom;
    helpFrom = null;
    help.setAttribute("hidden", "");
    if (back && back !== document.body && back.focus) {
      back.focus({ preventScroll: true });
      if (focusNode === back) {
        focusBy = helpFromBy;
        markFocus();
      }
    } else {
      helpClose.blur();
    }
  }

  /* keyAction's "help" shows the dialog or hides it, "close-help" hides it; true when there is a dialog. */
  function helpKey(action) {
    if (!help) {
      return false;
    }
    if (action === "help" && !helpOpen()) {
      openHelp();
    } else {
      closeHelp();
    }
    return true;
  }

  /* From `handle`'s card to the next card (step 1) or the previous one (-1) of the pane shown: stop it, scroll the
   * other to the middle of the viewport and focus its play button (which shows the ring, as after Tab). Nothing
   * starts, and no media element of either card is touched beyond the stop. False at the first or last card, so the
   * key scrolls the page there, to the header or the footer; but taken while that card is still scrolling into view
   * (a held arrow), as a native scroll would cut that scroll short. */
  function moveCard(handle, step) {
    var shown = shownHandles();
    var next = shown[shown.indexOf(handle) + step];
    if (!next) {
      return handle === moving;
    }
    handle.stop();
    return goToCard(next);
  }

  /* With no card in view: the down arrow goes to the first card of the pane shown whose top lies below the viewport's
   * top (from the page's top, the first card, also one peeking in at the bottom), the up arrow to the last card whose
   * bottom lies above the viewport's bottom (from the footer, the last card); nothing plays or stops. False when there
   * is no such card, so the key scrolls the page as usual. */
  function enterCards(step) {
    var shown = shownHandles();
    var height = viewportHeight();
    var target = null;
    for (var k = 0; k < shown.length; k++) {
      var box = shown[k].card.getBoundingClientRect();
      if (step > 0 && box.top >= 0) {
        target = shown[k];
        break;
      }
      if (step < 0 && box.bottom <= height) {
        target = shown[k];
      }
    }
    return !!target && goToCard(target);
  }

  /* Scroll `next`'s card to the middle of the viewport and focus its play button, as a move by key; the card is in
   * flight until it shows (flying). */
  function goToCard(next) {
    var reduced = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
    next.card.scrollIntoView({ block: "center", behavior: reduced ? "auto" : "smooth" });
    modality = "keyboard"; // a move by key: Space on the new play button is its own, as after Tab
    next.playButton.focus({ preventScroll: true }); // a focus scroll would cut the smooth one short
    remember(next);
    moving = next;
    window.clearTimeout(flightTimer); // only the latest move's timer ends the flight
    flightTimer = window.setTimeout(endFlight, FLIGHT_MS);
    return true;
  }

  /* Choose `handle`'s i-th output button through its click path; focus stays on, or goes to, the play button, and
   * the live region reads the button's label. False without that button. */
  function pickOutput(handle, i) {
    if (!(i >= 0 && i < handle.choices.length)) {
      return false;
    }
    handle.pick(i);
    handle.playButton.focus({ preventScroll: true });
    live.textContent = handle.choices[i].textContent.trim();
    remember(handle);
    return true;
  }

  /* Run `action` (keyAction's) on the current card; true when it ran. A held key (`repeat`) toggles and asks for the
   * help once, but still takes the key, so a held Space neither stutters the audio nor scrolls the page. */
  function runKey(action, repeat) {
    if (action === "help" || action === "close-help") {
      return repeat || helpKey(action);
    }
    var handle = currentCard();
    var step = action === "next-card" ? 1 : action === "prev-card" ? -1 : 0;
    if (!handle) {
      return step !== 0 && enterCards(step); // no card in view: only the arrows into the cards act
    }
    if (action === "toggle") {
      if (!repeat) {
        handle.toggle();
        remember(handle);
      }
      return true;
    }
    if (step !== 0) {
      return moveCard(handle, step);
    }
    if (action === "seek:-1" || action === "seek:1") {
      handle.seekBy(action === "seek:1" ? KEY_STEP : -KEY_STEP);
      remember(handle);
      return true;
    }
    if (action === "prev-output" || action === "next-output") {
      if (repeat) {
        return true; // a held arrow moves one output: each pick logs it and downloads the file
      }
      return pickOutput(handle, handle.pressedIndex() + (action === "next-output" ? 1 : -1));
    }
    return pickOutput(handle, parseInt(action.slice("pick:".length), 10) - 1);
  }

  /* The page's keys. A key already taken (the waveform's own, say) is left alone, and preventDefault is called only
   * when an action ran, so any other key keeps its usual meaning (Space and the arrows scroll without a card). */
  function onKey(event) {
    if (event.key === " ") {
      spaceTaken = false;
    }
    if (event.defaultPrevented) {
      return;
    }
    if (helpOpen() && event.key === "Tab") {
      // The dialog is modal and Close is its one control: Tab stays on it, with any modifier (Safari's Option+Tab
      // reaches buttons; Ctrl+Tab and Cmd+Tab never reach the page).
      event.preventDefault();
      helpClose.focus();
      return;
    }
    var mods = {
      shift: !!event.shiftKey,
      ctrl: !!event.ctrlKey,
      meta: !!event.metaKey,
      alt: !!event.altKey,
      composing: !!event.isComposing
    };
    var action = keyAction(event.key, mods, keyContext(event.target));
    if (action !== null && runKey(action, !!event.repeat)) {
      event.preventDefault();
      spaceTaken = event.key === " ";
    } else if (action === null && !/^(Shift|Control|Alt|Meta)$/.test(event.key)) {
      // A key the page leaves alone (Page Down, say) may scroll the page itself. A page key with nothing to do (a
      // held down arrow past the last card) keeps the flight, so the keys never jump back to where the scroll lags.
      endFlight();
    }
  }

  /* The keyup of a Space whose keydown ran an action is taken too: a browser may still activate the focused button on
   * that keyup (Firefox, after a taken keydown), which would play and pause, or open and close, at once. Any other
   * keyup is left alone, so a Space the page did not take (on a control reached with Tab) activates as always. */
  function onKeyUp(event) {
    if (event.key === " " && spaceTaken) {
      spaceTaken = false;
      event.preventDefault();
    }
  }

  if (handles.length && document.body) {
    live = make("div", "visually-hidden"); // Bootstrap's class: read by screen readers, not shown
    live.setAttribute("aria-live", "polite");
    document.body.appendChild(live);
    try {
      buildHelp();
    } catch (err) {
      help = null; // ? is then left to the browser
    }
    if (help) {
      try {
        buildHint(); // the hint names the dialog's key, so only with the dialog
      } catch (err) {
        /* The keys work without the hint. */
      }
    }
    var tabList = document.body.querySelector(".demo-tabs");
    if (tabList) {
      tabList.addEventListener("click", onTabClick);
      document.addEventListener("shown.bs.tab", function () {
        if (activePlayer && !inShownPane(activePlayer.card)) {
          activePlayer.stop();
        }
      }, true);
    }
    document.addEventListener("pointerdown", onPointer, true);
    // The visitor scrolls: a key move's flight ends (passive: these listeners never hold the scroll up).
    document.addEventListener("wheel", endFlight, { passive: true, capture: true });
    document.addEventListener("touchmove", endFlight, { passive: true, capture: true });
    document.addEventListener("mousedown", onPress, true);
    document.addEventListener("keydown", onTabKey, true);
    document.addEventListener("focusin", onFocusIn, true);
    document.addEventListener("keydown", onKey);
    document.addEventListener("keyup", onKeyUp);
  }
})();
