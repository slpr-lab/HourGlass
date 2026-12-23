/* HourGlass demo page: the audio files in byte ranges, for Safari.
 *
 * A Cloudflare Pages Function at /audio-range/* (this file's path under functions/). Safari, and every browser on
 * iOS and iPadOS, asks for audio with Range requests (first "bytes=0-1") and starts to play only after a long wait
 * when the server answers with the whole file (200), which is how Pages serves its static files. On those browsers
 * static/merged-player.js points an <audio> element at /audio-range/<tab>/<card>/<file>?v=<version> instead of
 * /audio/<tab>/<card>/<file>?v=<version> right before the player first uses it. Other browsers keep the static
 * /audio/ files and never run this Function.
 *
 * It fetches the static file /audio/<same path>?<same query> from the site's assets (env.ASSETS, so no Function runs
 * again), without the request headers in DROPPED, and answers:
 *   - no Range: that response, plus Accept-Ranges: bytes (the page reads this header as the sign that this Function
 *     ran);
 *   - one range, bytes=a-b, bytes=a- or bytes=-n: 206 with exactly those bytes, Content-Range: bytes a-b/size and
 *     their Content-Length (b is clamped to the last byte);
 *   - a range that starts at or past the end, or bytes=-0: 416 with a Content-Range that gives only the size;
 *   - several ranges, a malformed header, or an If-Range that is not the file's strong ETag: the whole file (200), as
 *     RFC 9110 allows;
 *   - HEAD: the same status and headers, without a body.
 * A 200 or 206 keeps the file's headers (Content-Type, ETag, X-Content-Type-Options and the rest) and carries
 * CACHE_CONTROL, the value _headers gives /audio/* (Pages does not apply _headers to a Function's response). A
 * response other than 200 (the 404 page of an unknown path) passes through unchanged, and so does every method
 * but GET and HEAD.
 *
 * On a day the account's daily Functions quota is used up, Pages skips Functions and serves the request from the
 * static files, where _redirects maps /audio-range/* to the same /audio/ file (whole files again, slow in Safari; the
 * page then shows a notice). If this Function throws, the request falls back the same way.
 *
 * Nothing is stored or logged.
 */

const PREFIX = "/audio-range/";
const STATIC_PREFIX = "/audio/";
const CACHE_CONTROL = "public, max-age=31536000, immutable"; // as _headers gives /audio/* and /audio-range/*
const RANGE = /^bytes=[ \t]*(\d*)-(\d*)[ \t]*$/i; // one range-spec; a list (with a comma) does not match
/* Request headers the static file is fetched without: the range itself, Accept-Encoding (so the ranges and their
 * Content-Range count the file's own bytes, never a compressed copy), Cookie (the files need none) and the
 * conditional headers (so the answer is always the whole file with status 200, to cut ranges from). */
const DROPPED = ["Range", "If-Range", "Accept-Encoding", "Cookie", "If-None-Match", "If-Modified-Since"];

/* The static file's URL: /audio-range/<path> -> /audio/<path>, the query kept. */
function staticUrl(requestUrl) {
  const url = new URL(requestUrl);
  url.pathname = url.pathname.startsWith(PREFIX) ? STATIC_PREFIX + url.pathname.slice(PREFIX.length) : STATIC_PREFIX;
  return url.toString();
}

/* The one range of a Range header as {first, last} (null for an absent bound), or null when the header is absent,
 * not a single bytes range, or invalid (last before first): then the whole file is sent. */
function parseRange(header) {
  const match = header === null ? null : RANGE.exec(header);
  if (!match || (match[1] === "" && match[2] === "")) {
    return null;
  }
  const first = match[1] === "" ? null : Number(match[1]);
  const last = match[2] === "" ? null : Number(match[2]);
  if (first !== null && last !== null && last < first) {
    return null;
  }
  return { first, last };
}

/* The bytes {start, end} (inclusive) of a range in a file of `size` bytes, or null when it is unsatisfiable. */
function resolveRange(range, size) {
  if (range.first === null) {
    // a suffix: the last `last` bytes
    if (range.last === 0 || size === 0) {
      return null;
    }
    return { start: Math.max(0, size - range.last), end: size - 1 };
  }
  if (range.first >= size) {
    return null;
  }
  return { start: range.first, end: range.last === null ? size - 1 : Math.min(range.last, size - 1) };
}

/* Whether a range may be sent: no If-Range, or one equal to the file's strong ETag. A date never matches (the files
 * carry no Last-Modified), nor does a weak ETag (RFC 9110, 13.1.5). */
function ifRangeHolds(ifRange, etag) {
  if (ifRange === null) {
    return true;
  }
  return etag !== null && !etag.startsWith("W/") && ifRange.trim() === etag;
}

/* `response`'s status and headers without its body (for HEAD); the unread body is released. */
async function bodiless(response, headers = response.headers, status = response.status) {
  if (response.body) {
    await response.body.cancel();
  }
  return new Response(null, { status, headers });
}

export async function onRequest(context) {
  const { request } = context;
  if (request.method !== "GET" && request.method !== "HEAD") {
    return context.next();
  }
  if (typeof context.passThroughOnException === "function") {
    context.passThroughOnException();
  }
  const forwarded = new Headers(request.headers);
  for (const name of DROPPED) {
    forwarded.delete(name);
  }
  const asset = await context.env.ASSETS.fetch(new Request(staticUrl(request.url), { method: "GET", headers: forwarded }));
  const head = request.method === "HEAD";
  if (asset.status !== 200) {
    return head ? bodiless(asset) : asset;
  }
  const headers = new Headers(asset.headers);
  headers.set("Accept-Ranges", "bytes");
  headers.set("Cache-Control", CACHE_CONTROL);
  const range = parseRange(request.headers.get("Range"));
  if (range === null || !ifRangeHolds(request.headers.get("If-Range"), asset.headers.get("ETag"))) {
    return head ? bodiless(asset, headers) : new Response(asset.body, { status: 200, headers });
  }
  const data = await asset.arrayBuffer();
  const size = data.byteLength;
  const bytes = resolveRange(range, size);
  if (bytes === null) {
    return new Response(null, {
      status: 416,
      headers: { "Accept-Ranges": "bytes", "Content-Range": `bytes */${size}` },
    });
  }
  headers.set("Content-Range", `bytes ${bytes.start}-${bytes.end}/${size}`);
  headers.set("Content-Length", String(bytes.end - bytes.start + 1));
  return new Response(head ? null : data.slice(bytes.start, bytes.end + 1), { status: 206, headers });
}
