/* HourGlass demo page: anonymous usage events, stored in Cloudflare D1.
 *
 * A Cloudflare Pages Function at POST /api/event (this file's path under functions/). The page's
 * static/logger.js sends batches as a text/plain body:
 *
 *   {"v": "<page build id>", "sid": "<random id of one page load>", "events": [{"type": "play", ...}, ...]}
 *
 * Each accepted event becomes one row of the table `events` (functions/schema.sql) through the D1
 * binding DB, all rows of a request in one DB.batch. The row holds the server time, the page build id,
 * the page-load id and the event's own fields, and the visitor's country when Cloudflare supplies it
 * (request.cf.country). Nothing else of the request is stored or logged: no IP address, user agent,
 * referrer path, query string, cookie or other header.
 *
 * A request is dropped whole (nothing stored) when its body is over MAX_BODY bytes, its type is not
 * text/plain, it does not come from the page's own origin (Sec-Fetch-Site other than same-origin, an
 * Origin other than this scheme, host and port, or neither header), its user agent looks automated,
 * its body is not JSON of that shape, its v has the wrong shape (a build id is 12 digits) or its sid not the
 * logger's 16 characters, or it holds no events or more than MAX_EVENTS. Within a kept request, an
 * event is dropped when it lacks a field its type needs or carries one its type does not have
 * (FIELDS), when its type, tab, card or system is not one the page has (for a link event, sys is the
 * clicked resource button's key, one of LINKS, and no system), when its seconds or position
 * are out of range, or when it is a view after the request's first one (the logger sends one view per
 * page load). A referrer host name or mobile flag of the wrong shape is stored as null.
 *
 * What a sender can choose: type, tab, card and system come from fixed sets (LINKS among them) and per-build
 * allowlists (functions/cards.js, the card folders of each tab, and functions/baselines.js, the baseline file
 * stems, both written by the build from the page's audio; the source tree's copies list none), and
 * seconds and positions are bounded numbers. The only sender-chosen strings stored are the random
 * per-page-load id (16 characters), one referrer host of up to 100 letters, digits, dots and hyphens
 * (view events only, so at most one per request) and the build number (12 digits).
 *
 * Every POST is answered 204, also when the binding is missing (preview deployments) or D1 refuses the
 * write (over the free quota): the page never sees an error. Other methods are answered 405.
 *
 * Retention: events are kept six months at most. One in 20 writes also deletes rows older than 180 days
 * from the oldest 100 (PURGE). This purge has two limits: it runs only when someone posts events, so after
 * a quiet period old rows wait for the next visits; and it removes about 5 rows per write on average
 * (1 in 20 writes x 100) while one request can store up to 20 events. It is a best-effort supplement: the
 * six-month bound holds through the site's maintainers, who either purge old rows by hand every month or
 * end logging and delete the data within six months of the first event.
 */

import { BASELINES } from "../baselines.js";
import { CARDS } from "../cards.js";

const MAX_BODY = 4096; // bytes
const MAX_EVENTS = 20;
const MAX_SEC = 3600; // listened or active seconds
const MAX_POS = 600; // seek target, seconds into a clip

/* Per event type: the fields it carries ("?" marks one that may be absent); it may carry no other. */
const FIELDS = {
  view: ["tab?", "ref?", "mobile?"],
  tab: ["tab"],
  play: ["tab", "card", "sys"],
  end: ["tab", "card", "sys"],
  listen: ["tab", "card", "sys", "sec"],
  seek: ["tab", "card", "sys", "pos"],
  baselines: ["tab", "card"],
  output: ["tab", "card", "sys"],
  leave: ["sec"],
  link: ["sys", "tab?"],
};
const TABS = new Set(["seed", "hard_en", "raon", "asr"]);
/* The audio file stems on the page: the prompt, our output, the ground truth, the ASR input, and the
 * baselines on the page (audio/<tab>/<card>/<stem>.<ext>). */
const SYSTEMS = new Set(["ours", "prompt", "truth", "input", ...BASELINES]);
/* The resource buttons' data-link keys, the sys of a link event (and of no other type): Paper, Weights and Code
 * under the affiliation, and with _bottom in the footer row. */
const LINKS = new Set(["paper", "weights", "code", "paper_bottom", "weights_bottom", "code_bottom"]);
const CARD_SETS = new Map(Object.entries(CARDS).map(([tab, cards]) => [tab, new Set(cards)]));
const SID = /^[a-z0-9]{16}$/;
const BUILD = /^[0-9]{12}$/; // the build id render.py stamps on the page
const HOST = /^[a-z0-9.-]{1,100}$/;
const COUNTRY = /^[A-Z0-9]{2}$/;
/* Crawlers, link previewers, headless browsers and HTTP libraries; (?<!cu) keeps Cubot phones. */
const AUTOMATED = /(?<!cu)bot|crawl|spider|slurp|headless|lighthouse|pagespeed|phantomjs|selenium|puppeteer|playwright|curl|wget|python|httpclient|okhttp|go-http-client|node-fetch|axios|facebookexternalhit/i;
const INSERT =
  "INSERT INTO events (ts, v, sid, type, tab, card, sys, sec, pos, ref, country, mobile) " +
  "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)";
/* Retention: events are kept six months at most. D1 has no expiry, so 1 in PURGE_EVERY writes also deletes, among
 * the oldest PURGE_LIMIT rows (ids grow with the server time, so the oldest rows are a primary-key prefix and no
 * index is needed), those older than RETENTION_MS. Such a purge reads about 2 * PURGE_LIMIT rows. */
const RETENTION_MS = 180 * 24 * 60 * 60 * 1000; // 180 days, within six months
const PURGE_EVERY = 20;
const PURGE_LIMIT = 100;
const PURGE = `DELETE FROM events WHERE id IN (SELECT id FROM events ORDER BY id LIMIT ${PURGE_LIMIT}) AND ts < ?`;
const INVALID = Symbol("invalid");

function noContent() {
  return new Response(null, { status: 204, headers: { "Cache-Control": "no-store" } });
}

/* The body as text, or null when it is longer than `limit` bytes (read no further than that). */
async function readCapped(request, limit) {
  const declared = Number(request.headers.get("Content-Length"));
  if (declared > limit) {
    return null;
  }
  if (!request.body) {
    return "";
  }
  const reader = request.body.getReader();
  const chunks = [];
  let total = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    total += value.byteLength;
    if (total > limit) {
      await reader.cancel().catch(() => {});
      return null;
    }
    chunks.push(value);
  }
  const bytes = new Uint8Array(total);
  let at = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, at);
    at += chunk.byteLength;
  }
  return new TextDecoder().decode(bytes);
}

function isTextPlain(request) {
  const type = request.headers.get("Content-Type") || "";
  return type.split(";")[0].trim().toLowerCase() === "text/plain";
}

/* Sent by the page itself: Sec-Fetch-Site, when present, is same-origin; Origin, when present, is this
 * scheme, host and port; and at least one of the two is present (every browser with sendBeacon sends
 * Origin on a POST, and Safari before 16.4 sends no Sec-Fetch-Site). */
function isSameOrigin(request) {
  const site = request.headers.get("Sec-Fetch-Site");
  const origin = request.headers.get("Origin");
  if (site !== null && site !== "same-origin") {
    return false;
  }
  if (origin !== null) {
    try {
      if (new URL(origin).origin !== new URL(request.url).origin) {
        return false;
      }
    } catch (err) {
      return false;
    }
  }
  return site !== null || origin !== null;
}

function isAutomated(request) {
  const agent = request.headers.get("User-Agent") || "";
  return agent === "" || AUTOMATED.test(agent);
}

/* null when absent, the value when `ok(value)`, else INVALID. */
function optional(value, ok) {
  if (value === undefined || value === null) {
    return null;
  }
  return ok(value) ? value : INVALID;
}

function inRange(max) {
  return (value) => typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= max;
}

function matches(pattern) {
  return (value) => typeof value === "string" && pattern.test(value);
}

function isAbsent(value) {
  return value === undefined || value === null;
}

/* The event has the fields of its type (FIELDS): every one it needs and no other. */
function hasItsFields(event) {
  const spec = FIELDS[event.type];
  const names = new Set(["type", ...spec.map((field) => field.replace("?", ""))]);
  if (Object.keys(event).some((key) => !names.has(key))) {
    return false;
  }
  return spec.every((field) => field.endsWith("?") || !isAbsent(event[field]));
}

/* The bound values of one event, or null to drop it. */
function rowOf(event, ts, v, sid, country) {
  if (
    !event ||
    typeof event !== "object" ||
    Array.isArray(event) ||
    typeof event.type !== "string" ||
    !Object.hasOwn(FIELDS, event.type)
  ) {
    return null;
  }
  if (!hasItsFields(event)) {
    return null;
  }
  const tab = optional(event.tab, (x) => TABS.has(x));
  const cards = typeof tab === "string" ? CARD_SETS.get(tab) : undefined;
  const card = optional(event.card, (x) => cards !== undefined && cards.has(x));
  const systems = event.type === "link" ? LINKS : SYSTEMS;
  const sys = optional(event.sys, (x) => systems.has(x));
  const sec = optional(event.sec, inRange(MAX_SEC));
  const pos = optional(event.pos, inRange(MAX_POS));
  if ([tab, card, sys, sec, pos].includes(INVALID)) {
    return null;
  }
  const ref = matches(HOST)(event.ref) ? event.ref : null;
  const mobile = event.mobile === 1 || event.mobile === true ? 1 : event.mobile === 0 || event.mobile === false ? 0 : null;
  return [ts, v, sid, event.type, tab, card, sys, sec, pos, ref, country, mobile];
}

/* The rows of a request body, or null to drop the request. */
function rowsOf(text, ts, country) {
  let body;
  try {
    body = JSON.parse(text);
  } catch (err) {
    return null;
  }
  if (!body || typeof body !== "object" || Array.isArray(body) || !matches(SID)(body.sid)) {
    return null;
  }
  const events = body.events;
  if (!Array.isArray(events) || events.length === 0 || events.length > MAX_EVENTS || !matches(BUILD)(body.v)) {
    return null;
  }
  let viewSeen = false;
  const rows = [];
  for (const event of events) {
    if (event && event.type === "view") {
      if (viewSeen) {
        continue; // one view per request, so at most one referrer
      }
      viewSeen = true;
    }
    const row = rowOf(event, ts, body.v, body.sid, country);
    if (row !== null) {
      rows.push(row);
    }
  }
  return rows;
}

export async function onRequestPost(context) {
  try {
    const { request, env } = context;
    if (!isTextPlain(request) || !isSameOrigin(request) || isAutomated(request)) {
      return noContent();
    }
    const text = await readCapped(request, MAX_BODY);
    if (text === null) {
      return noContent();
    }
    const cf = request.cf;
    const country = cf && matches(COUNTRY)(cf.country) ? cf.country : null;
    const ts = Date.now();
    const rows = rowsOf(text, ts, country);
    if (!rows || rows.length === 0) {
      return noContent();
    }
    if (!env || !env.DB) {
      console.error("event: no D1 binding DB on this deployment");
      return noContent();
    }
    const statement = env.DB.prepare(INSERT);
    await store(env.DB, rows.map((row) => statement.bind(...row)), ts);
  } catch (err) {
    console.error("event: not stored:", err && err.message ? err.message : String(err));
  }
  return noContent();
}

/* The purge statement for a write at `ts` on a sampled 1 in PURGE_EVERY writes, else null (also when it cannot
 * be prepared: the purge never stands in the way of the events). */
function samplePurge(db, ts) {
  if (Math.random() * PURGE_EVERY >= 1) {
    return null;
  }
  try {
    return db.prepare(PURGE).bind(ts - RETENTION_MS);
  } catch (err) {
    console.error("event: purge skipped:", err && err.message ? err.message : String(err));
    return null;
  }
}

/* Write the inserts in one batch, with the sampled purge as its last statement. When that batch fails, the
 * inserts are written once more without the purge. D1 runs a batch as one transaction, so after an ordinary
 * failure (for example the purge failing) nothing of the first batch is stored and the retry stores the events
 * once. If the first batch was in fact committed and only the call failed (a timeout after the commit), the
 * retry stores the events a second time, as rows with the same ts and sid. */
async function store(db, inserts, ts) {
  const purge = samplePurge(db, ts);
  if (purge === null) {
    await db.batch(inserts);
    return;
  }
  try {
    await db.batch([...inserts, purge]);
  } catch (err) {
    console.error("event: batch failed, retrying without the purge:", err && err.message ? err.message : String(err));
    await db.batch(inserts);
  }
}

export async function onRequest(context) {
  if (context.request.method === "POST") {
    return onRequestPost(context);
  }
  return new Response(null, { status: 405, headers: { Allow: "POST" } });
}
