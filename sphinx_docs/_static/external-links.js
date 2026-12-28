/* Open off-site links in a new tab.
 *
 * Covers every link on the page in one pass, whatever produced it: the hero
 * buttons and cards on the landing page, prose links, the "Elsewhere" entries
 * in the sidebar toctree, and the GitHub icon in the footer. Links that stay
 * on this site keep normal navigation, so moving around the docs does not
 * leave a trail of tabs behind.
 *
 * `rel="noopener noreferrer"` goes on with the target: without it, the opened
 * page gets a handle on this one through `window.opener`.
 */
(function () {
  "use strict";

  function markExternalLinks(root) {
    var here = window.location.hostname;

    root.querySelectorAll("a[href]").forEach(function (anchor) {
      var url;
      try {
        url = new URL(anchor.getAttribute("href"), window.location.href);
      } catch (err) {
        return; // not a resolvable URL (e.g. "#", "javascript:")
      }

      // Only web links; leave mailto:, file: and friends alone.
      if (url.protocol !== "http:" && url.protocol !== "https:") {
        return;
      }

      // Same site — including the file:// case, where hostname is empty.
      if (!url.hostname || url.hostname === here) {
        return;
      }

      anchor.setAttribute("target", "_blank");

      var rel = (anchor.getAttribute("rel") || "").split(/\s+/).filter(Boolean);
      ["noopener", "noreferrer"].forEach(function (token) {
        if (rel.indexOf(token) === -1) {
          rel.push(token);
        }
      });
      anchor.setAttribute("rel", rel.join(" "));
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", function () {
      markExternalLinks(document);
    });
  } else {
    markExternalLinks(document);
  }
})();
