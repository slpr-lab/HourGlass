/* HourGlass demo page: the contact e-mail address, given only to a visitor whom Cloudflare Turnstile accepts.
 *
 * A Cloudflare Pages Function at POST /api/contact (this file's path under functions/). The address is written
 * nowhere on the page or in its files: the footer's "Show e-mail address" button (static/contact.js) loads Turnstile
 * when it is clicked and posts the widget's token here as JSON, {"token": "<token>"}. This Function checks the token
 * with Turnstile's siteverify endpoint and only then answers {"email": "<address>"}.
 *
 * Settings of the Pages project (Production), read only here:
 *   TURNSTILE_SECRET  the Turnstile widget's secret key (a secret);
 *   CONTACT_EMAIL     the address to give out (a secret).
 * Either one missing gives 503, without saying which.
 *
 * A request is refused with 403 and the same short body, without saying why, when its body is over MAX_BODY bytes,
 * its type is not application/json, it does not come from the page's own origin (Sec-Fetch-Site other than
 * same-origin, an Origin other than this scheme, host and port, or neither header), its user agent looks automated,
 * its body is not {"token": <string of MIN_TOKEN to MAX_TOKEN printable characters>}, or siteverify does not answer
 * in time with success true, the hostname of this request and the action "contact" (the action static/contact.js
 * gives the widget). Only the secret and the token are sent to siteverify (not the visitor's IP address). Other
 * methods are answered 405.
 *
 * Nothing is stored or logged: no D1, no console output, no token or address in any log. Every answer carries
 * Cache-Control: no-store.
 *
 * readCapped, isSameOrigin, AUTOMATED and isAutomated are copies of the same code in api/event.js
 * (tests/js/test_contact_function.mjs checks that the copies match).
 */

const MAX_BODY = 4096; // bytes
const MIN_TOKEN = 16; // characters; Cloudflare's test token XXXX.DUMMY.TOKEN.XXXX has 21
const MAX_TOKEN = 2048; // characters, the longest token Turnstile issues
const TOKEN = /^[\x21-\x7e]+$/; // printable ASCII, no spaces
const ACTION = "contact";
const SITEVERIFY = "https://challenges.cloudflare.com/turnstile/v0/siteverify";
const SITEVERIFY_TIMEOUT_MS = 5000;
/* Crawlers, link previewers, headless browsers and HTTP libraries; (?<!cu) keeps Cubot phones. */
const AUTOMATED = /(?<!cu)bot|crawl|spider|slurp|headless|lighthouse|pagespeed|phantomjs|selenium|puppeteer|playwright|curl|wget|python|httpclient|okhttp|go-http-client|node-fetch|axios|facebookexternalhit/i;

function json(status, body, extra = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", "Cache-Control": "no-store", ...extra },
  });
}

function refused() {
  return json(403, { error: "refused" });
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

function isJson(request) {
  const type = request.headers.get("Content-Type") || "";
  return type.split(";")[0].trim().toLowerCase() === "application/json";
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

/* The token of a body {"token": "..."}, or null. */
function tokenOf(text) {
  let body;
  try {
    body = JSON.parse(text);
  } catch (err) {
    return null;
  }
  if (!body || typeof body !== "object" || Array.isArray(body)) {
    return null;
  }
  const token = body.token;
  const plausible = typeof token === "string" && token.length >= MIN_TOKEN && token.length <= MAX_TOKEN;
  return plausible && TOKEN.test(token) ? token : null;
}

/* Whether siteverify accepts `token` for a widget with action ACTION served on `hostname`. Any error, timeout or
 * answer of another shape is a refusal. */
async function verified(token, secret, hostname) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), SITEVERIFY_TIMEOUT_MS);
  try {
    const response = await fetch(SITEVERIFY, {
      method: "POST",
      body: new URLSearchParams({ secret, response: token }),
      signal: controller.signal,
    });
    if (!response.ok) {
      return false;
    }
    const outcome = await response.json();
    return (
      Boolean(outcome) &&
      outcome.success === true &&
      outcome.hostname === hostname &&
      outcome.action === ACTION
    );
  } catch (err) {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

export async function onRequestPost(context) {
  try {
    const { request, env } = context;
    if (!isJson(request) || !isSameOrigin(request) || isAutomated(request)) {
      return refused();
    }
    const secret = env && env.TURNSTILE_SECRET;
    const email = env && env.CONTACT_EMAIL;
    if (typeof secret !== "string" || secret === "" || typeof email !== "string" || email === "") {
      return json(503, { error: "unavailable" });
    }
    const text = await readCapped(request, MAX_BODY);
    const token = text === null ? null : tokenOf(text);
    if (token === null || !(await verified(token, secret, new URL(request.url).hostname))) {
      return refused();
    }
    return json(200, { email });
  } catch (err) {
    return refused();
  }
}

export async function onRequest(context) {
  if (context.request.method === "POST") {
    return onRequestPost(context);
  }
  return json(405, { error: "method" }, { Allow: "POST" });
}
