/* HourGlass demo page: the footer's "Show e-mail address" button (see the privacy note in the page footer).
 *
 * The contact address is written nowhere on the page or in its files. The button (#contact-reveal, its Turnstile site
 * key in data-sitekey) is hidden in the HTML, so a visitor without JavaScript sees the <noscript> note instead; this
 * script shows it. Nothing loads from challenges.cloudflare.com until it is clicked. Then, once per page, the script
 * inserts Cloudflare Turnstile's api.js (explicit rendering) and renders the widget below the note, with the action
 * "contact". When Turnstile gives a token, the widget is removed and the token is posted as JSON to the page's
 * Function at api/contact (functions/api/contact.js), which checks it with Turnstile and answers {"email": ...}.
 * The button is then replaced by a mailto: link showing the address, and the link gets the focus.
 *
 * A failed check, a refusal or an error shows a short note after the button and leaves the button to be clicked
 * again; every retry is a new click, a new widget and a new token (a token is good for one check). Nothing is retried
 * by itself: the widget runs with retry "never", and expired or timed-out widgets are removed. The script sets no
 * cookies, uses no browser storage and sends nothing to the page's visitor log (static/logger.js does not log this
 * button or the link). A button without a well-formed site key (a page built before the widget existed is rendered
 * with the button disabled) is left alone.
 *
 * The helpers before the page code are pure; node's tests load them through module.exports.
 */
(function () {
  "use strict";

  var SCRIPT_SRC = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
  var ENDPOINT = "api/contact"; // relative to the page, like every other reference on it
  var ACTION = "contact"; // functions/api/contact.js accepts only tokens of this action
  var ANSWER_MS = 20000; // a request to api/contact that has not answered by then counts as a network error
  var NOTES = {
    failed: "the check did not succeed; please try again",
    network: "the server could not be reached; please try again",
    script: "the check could not be loaded; please try again"
  };

  /* A Turnstile site key: a digit, "x" and letters, digits, "_" or "-" (real keys start 0x, test keys 1x to 3x). */
  function validSitekey(value) {
    return typeof value === "string" && /^[0-9]x[A-Za-z0-9_-]{8,64}$/.test(value);
  }

  /* An address fit for a mailto: link: one @, no spaces, quotes, angle brackets or URL syntax, at most 254 chars. */
  function validEmail(value) {
    return typeof value === "string" && value.length <= 254 && /^[^\s@<>"'?#&:\/\\]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$/.test(value);
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      ACTION: ACTION,
      ENDPOINT: ENDPOINT,
      NOTES: NOTES,
      SCRIPT_SRC: SCRIPT_SRC,
      validEmail: validEmail,
      validSitekey: validSitekey
    };
  }
  if (typeof document === "undefined") {
    return;
  }

  /* ---- the page ------------------------------------------------------------------------------ */

  try {
    var win = window;
    var button = document.getElementById("contact-reveal");
    var sitekey = button ? button.getAttribute("data-sitekey") : null;
    if (!button || !validSitekey(sitekey)) {
      return;
    }
    var note = document.createElement("span");
    note.className = "contact-note";
    note.setAttribute("role", "status");
    button.parentNode.insertBefore(note, button.nextSibling);
    button.removeAttribute("hidden");

    var busy = false;
    var attempt = 0; // each click starts a new attempt; a late answer to an older one is ignored
    var box = null; // the widget's container
    var widgetId = null;

    var say = function (text) {
      note.textContent = text ? " (" + text + ")" : "";
    };

    /* Remove the widget and its container; after the current callback, as Turnstile may still be in it. */
    var dropWidget = function () {
      var id = widgetId;
      var el = box;
      widgetId = null;
      box = null;
      win.setTimeout(function () {
        try {
          if (id !== null && win.turnstile) {
            win.turnstile.remove(id);
          }
        } catch (err) {
          /* already gone */
        }
        if (el && el.parentNode) {
          el.parentNode.removeChild(el);
        }
      }, 0);
    };

    /* End an attempt without the address: the note, and the button ready for another click. */
    var fail = function (which, text) {
      if (which !== attempt || !busy) {
        return;
      }
      busy = false;
      dropWidget();
      button.removeAttribute("aria-disabled");
      say(text);
      button.focus();
    };

    var reveal = function (which, email) {
      if (which !== attempt || !busy) {
        return;
      }
      busy = false;
      var link = document.createElement("a");
      link.className = "contact-address";
      link.setAttribute("href", "mailto:" + email);
      link.textContent = email;
      button.parentNode.replaceChild(link, button);
      say("");
      link.focus();
    };

    var ask = function (which, token) {
      var timer = win.setTimeout(function () {
        fail(which, NOTES.network);
      }, ANSWER_MS);
      var NETWORK = {};
      win
        .fetch(ENDPOINT, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ token: token }),
          credentials: "omit",
          mode: "same-origin",
          cache: "no-store"
        })
        .then(
          function (response) {
            return response.ok ? response.json().then(null, function () { return null; }) : null;
          },
          function () {
            return NETWORK;
          }
        )
        .then(function (data) {
          win.clearTimeout(timer);
          if (data === NETWORK) {
            fail(which, NOTES.network);
          } else if (data && validEmail(data.email)) {
            reveal(which, data.email);
          } else {
            fail(which, NOTES.failed);
          }
        })
        .then(null, function () {
          fail(which, NOTES.failed);
        });
    };

    var render = function (which) {
      if (which !== attempt || !busy) {
        return;
      }
      box = document.createElement("div");
      box.className = "contact-widget";
      var paragraph = button.closest ? button.closest("p") : null;
      var anchor = paragraph || button;
      anchor.parentNode.insertBefore(box, anchor.nextSibling);
      try {
        widgetId = win.turnstile.render(box, {
          sitekey: sitekey,
          action: ACTION,
          theme: "light", // the page declares color-scheme: light
          retry: "never",
          "refresh-expired": "never",
          "refresh-timeout": "never",
          "response-field": false,
          "feedback-enabled": false,
          callback: function (token) {
            if (which !== attempt || !busy) {
              return;
            }
            dropWidget();
            ask(which, token);
          },
          "error-callback": function () {
            fail(which, NOTES.failed);
            return true; // handled: Turnstile need not report it
          },
          "expired-callback": function () {
            fail(which, NOTES.failed);
          },
          "timeout-callback": function () {
            fail(which, NOTES.failed);
          },
          "unsupported-callback": function () {
            fail(which, NOTES.failed);
          }
        });
      } catch (err) {
        fail(which, NOTES.failed);
      }
    };

    /* Turnstile's api.js, inserted once: a script that failed to load is removed, so the next click tries again. */
    var withTurnstile = function (which) {
      if (win.turnstile && typeof win.turnstile.render === "function") {
        render(which);
        return;
      }
      var script = document.createElement("script");
      script.src = SCRIPT_SRC;
      script.async = true;
      script.onload = function () {
        if (win.turnstile && typeof win.turnstile.render === "function") {
          render(which);
        } else {
          fail(which, NOTES.script);
        }
      };
      script.onerror = function () {
        if (script.parentNode) {
          script.parentNode.removeChild(script);
        }
        fail(which, NOTES.script);
      };
      (document.head || document.body).appendChild(script);
    };

    button.addEventListener("click", function () {
      if (busy) {
        return;
      }
      busy = true;
      attempt += 1;
      button.setAttribute("aria-disabled", "true");
      say("");
      try {
        withTurnstile(attempt);
      } catch (err) {
        fail(attempt, NOTES.script);
      }
    });
  } catch (err) {
    /* The button could not be set up; the page works without it. */
  }
})();
