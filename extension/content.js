// Feed Analyzer content script: runs on x.com, after shared.js.
// Finds posts as they appear, skips ones already seen, and sends them in
// batches to the background service worker, which calls our server.
// (We can't call the server from here: x.com's page security blocks it.)
// Then labels each post with a colored frame, and shows, blurs or hides it
// according to the popup's settings.

// All x.com DOM selectors live here. If X changes its page, fix them here only.
const SELECTORS = {
  post: 'article[data-testid="tweet"]', // one post in the feed
  text: '[data-testid="tweetText"]', // the post's text (the first match is the main post, not a quote)
  permalink: 'a[href*="/status/"]:has(> time)', // the timestamp link, which points to the post itself
  activeTab: '[data-testid="primaryColumn"] [role="tab"][aria-selected="true"]', // selected Home tab
};

// The Home page, and the names of its tabs (English only) -> feed ids from shared.js.
const HOME_PATH = "/home";
const TAB_NAMES = { "for you": "for_you", following: "following" };

// X puts a language code on each post's text (lang="en", lang="es", ...).
// We only classify English, plus X's codes for "no real language" (emoji only,
// links only, undetermined), since those are usually short English-feed posts.
const LANGUAGES_TO_CLASSIFY = new Set(["en", "und", "zxx", "qme", "qam", "qct", "qht", "qst"]);

const BATCH_SIZE = 10; // send as soon as this many posts are waiting...
const BATCH_DELAY_MS = 300; // ...or at most this long after the first waiting post
const SCAN_DELAY_MS = 250; // X changes the page constantly; scan at most this often

// Posts already sent (or waiting to be sent), as "feed|key": a post seen again
// under the other tab is sent again, so each feed's breakdown counts it.
const seenKeys = new Set();
let queue = []; // [{ key, text, feed }] waiting to be sent
let batchTimer = null;
let scanTimer = null;

// Results are kept by post key, not by element: X deletes and rebuilds post
// elements as you scroll, so each scan looks the result up again (applyFilter).
const results = new Map(); // key -> { category, confidence }
const revealed = new Set(); // keys of blurred posts the user clicked to show
let filters = { ...DEFAULT_FILTERS };

// Read a post's text, keeping emoji (X draws them as <img alt="👇">).
function readText(textElement) {
  const copy = textElement.cloneNode(true);
  copy.querySelectorAll("img[alt]").forEach((img) => img.replaceWith(img.alt));
  return copy.textContent.trim();
}

// A stable ID for a post: its /status/ URL, or the text itself if there's no link.
function postKey(article, text) {
  const link = article.querySelector(SELECTORS.permalink);
  return link ? link.getAttribute("href") : "text:" + text;
}

// True if the post is English (or has no language). Posts without a lang tag are kept.
function isEnglish(textElement) {
  const lang = textElement.getAttribute("lang");
  return !lang || LANGUAGES_TO_CLASSIFY.has(lang);
}

// The post's text element, text and key, or null if it has no text to classify
// (image/video-only posts).
function readPost(article) {
  const textElement = article.querySelector(SELECTORS.text);
  if (!textElement) return null;
  const text = readText(textElement);
  if (!text) return null;
  return { textElement, text, key: postKey(article, text) };
}

function setAttribute(element, name, value) {
  if (element.getAttribute(name) !== value) element.setAttribute(name, value);
}

// Mark a post with its category, its badge text and what to do with it;
// content.css draws the colored frame and badge, and does the blurring and hiding.
function applyFilter(article, key) {
  const result = results.get(key);
  let action = actionFor(result, filters);
  if (action === "blur" && revealed.has(key)) action = "show";

  setAttribute(article, "data-fa-key", key);
  setAttribute(article, "data-fa-action", action);
  if (result) {
    setAttribute(article, "data-fa-category", result.category);
    setAttribute(article, "data-fa-certain", isUncertain(result) ? "no" : "yes");
    setAttribute(article, "data-fa-label", labelFor(result));
  }
}

// Frames and badges are on or off for the whole page, via one attribute on <html>.
function setShowLabels(show) {
  setAttribute(document.documentElement, "data-fa-show-labels", show ? "on" : "off");
}

// Re-apply the filters to every post on the page (new results or new settings).
function applyAll() {
  for (const article of document.querySelectorAll(SELECTORS.post)) {
    const post = readPost(article);
    if (post) applyFilter(article, post.key);
  }
}

// "for_you" or "following" when the Home page shows that tab, otherwise
// "unknown" (other pages, no tab found, X in another language, list tabs).
// Never guesses.
function currentFeed() {
  if (location.pathname !== HOME_PATH) return "unknown";
  const tab = document.querySelector(SELECTORS.activeTab);
  const name = tab?.textContent.trim().toLowerCase();
  return TAB_NAMES[name] ?? "unknown";
}

// Look for new posts on the page, apply the filters, and queue new posts.
function scanPage() {
  scanTimer = null;
  const feed = currentFeed();
  let skipped = 0;
  for (const article of document.querySelectorAll(SELECTORS.post)) {
    const post = readPost(article);
    if (!post) continue;
    const { textElement, text, key } = post;

    applyFilter(article, key);
    const seenKey = `${feed}|${key}`;
    if (seenKeys.has(seenKey)) continue;

    seenKeys.add(seenKey);
    if (isEnglish(textElement)) {
      queue.push({ key, text, feed });
    } else {
      skipped++;
    }
  }

  if (skipped > 0) {
    try {
      // The empty callback reads lastError so the browser doesn't warn about it.
      chrome.runtime.sendMessage(
        { type: "skipped", count: skipped, feed },
        () => chrome.runtime.lastError
      );
    } catch {
      // Extension was reloaded while this tab stayed open; nothing to do.
    }
  }

  if (queue.length >= BATCH_SIZE) {
    sendBatch();
  } else if (queue.length > 0 && !batchTimer) {
    // Start the timer once and let it run: restarting it on every scan would
    // keep pushing it back, because X changes the page (and so we scan) all the time.
    batchTimer = setTimeout(sendBatch, BATCH_DELAY_MS);
  }
}

// Send everything in the queue to the service worker and log the results.
function sendBatch() {
  clearTimeout(batchTimer);
  batchTimer = null;
  if (queue.length === 0) return;

  const batch = queue;
  queue = [];

  const onFailure = (message) => {
    console.warn(`[FeedAnalyzer] ${message}`);
    // Forget these posts so they're retried on the next scan.
    batch.forEach((post) => seenKeys.delete(`${post.feed}|${post.key}`));
  };

  try {
    chrome.runtime.sendMessage(
      {
        type: "classify",
        posts: batch.map((post) => post.text),
        feeds: batch.map((post) => post.feed),
      },
      (response) => {
        if (chrome.runtime.lastError) return onFailure(chrome.runtime.lastError.message);
        if (!response.ok) return onFailure(response.error);

        response.results.forEach((result, i) => {
          results.set(batch[i].key, result);
          const preview = batch[i].text.slice(0, 80).replace(/\s+/g, " ");
          console.log(
            `[FeedAnalyzer] ${result.category} (${result.confidence.toFixed(2)}) ` +
              `[${batch[i].feed}]: "${preview}"`
          );
        });
        applyAll();
      }
    );
  } catch (error) {
    // Happens after the extension is reloaded while this tab stays open.
    onFailure(`${error.message}. Reload the page.`);
  }
}

// A click on a blurred post reveals it, and doesn't also open the post.
// Capture phase, so this runs before X's own click handlers.
document.addEventListener(
  "click",
  (event) => {
    const article = event.target.closest?.('[data-fa-action="blur"]');
    if (!article) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    revealed.add(article.getAttribute("data-fa-key"));
    article.setAttribute("data-fa-action", "show");
  },
  true
);

// Load the filter and label settings, and apply changes from the popup right away.
setShowLabels(DEFAULT_SHOW_LABELS);
chrome.storage.local.get(["filters", "showLabels"], (stored) => {
  filters = { ...DEFAULT_FILTERS, ...stored?.filters };
  setShowLabels(stored?.showLabels ?? DEFAULT_SHOW_LABELS);
  applyAll();
});
chrome.storage.onChanged.addListener((changes, area) => {
  if (area !== "local") return;
  if (changes.showLabels) setShowLabels(changes.showLabels.newValue ?? DEFAULT_SHOW_LABELS);
  if (changes.filters) {
    filters = { ...DEFAULT_FILTERS, ...changes.filters.newValue };
    applyAll();
  }
});

// Re-scan whenever X adds content (scrolling, new posts loading).
new MutationObserver(() => {
  if (!scanTimer) scanTimer = setTimeout(scanPage, SCAN_DELAY_MS);
}).observe(document.body, { childList: true, subtree: true });

scanPage();
console.log("[FeedAnalyzer] content script loaded");
