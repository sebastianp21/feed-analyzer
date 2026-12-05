// Feed Analyzer: constants and helpers shared by the popup, the content script
// and the background script. Loaded before popup.js (popup.html), content.js
// (manifest.json content_scripts) and background.js (manifest.json background
// "scripts" in Firefox; importScripts in Chrome's service worker).

// Results with confidence below this count as "uncertain": the popup shows them
// in their own bar, leaves them out of the summary line, and they are never
// blurred or hidden. The server API is unchanged; this only affects how the
// extension uses results. Fine-tuned models rarely score below 0.5, so raise
// this (e.g. to 0.7) if "uncertain" almost never shows up.
const UNCERTAIN_BELOW = 0.5;

// Display order (same as the tie rule) and names.
const CATEGORIES = [
  { id: "outrage", label: "Outrage" },
  { id: "clickbait", label: "Clickbait" },
  { id: "news", label: "News" },
  { id: "other", label: "Other" },
];

// Colored frame and badge on each classified post (content.css draws them).
// Saved in storage.local as "showLabels"; on unless turned off in the popup.
const DEFAULT_SHOW_LABELS = true;

// Badge text for a post: "News 0.97", or "Uncertain · news 0.42" below
// UNCERTAIN_BELOW. The number is the model's confidence (0 to 1) in that
// category, on the same scale as UNCERTAIN_BELOW.
function labelFor(result) {
  // Rounded down, so a value just under the threshold (0.499) never shows as 0.50.
  // (The tiny 1e-9 keeps float errors like 0.29 * 100 = 28.999... from showing 0.28.)
  const confidence = (Math.floor(result.confidence * 100 + 1e-9) / 100).toFixed(2);
  if (isUncertain(result)) return `Uncertain · ${result.category} ${confidence}`;
  const category = CATEGORIES.find((c) => c.id === result.category);
  return `${category?.label ?? result.category} ${confidence}`;
}

// What to do with posts of each category. Saved in storage.local as "filters".
const FILTER_ACTIONS = ["show", "blur", "hide"];
const DEFAULT_FILTERS = Object.fromEntries(CATEGORIES.map((c) => [c.id, "show"]));

// Which home tab a post was seen on. "unknown" when the tab can't be detected
// (another page than /home, X in another language, a pinned list tab, ...).
const FEEDS = [
  { id: "for_you", label: "For you" },
  { id: "following", label: "Following" },
  { id: "unknown", label: "Unknown" },
];

// Stats kept in storage.session: the last results and the non-English count
// per feed, the feed of the newest result, and the last error.
function emptyStats() {
  return {
    feeds: Object.fromEntries(FEEDS.map((f) => [f.id, { recent: [], skipped: 0 }])),
    lastFeed: null,
    lastError: null,
  };
}

// Stats from storage, or empty stats if there are none or they're in an older shape.
function normalizeStats(stats) {
  const empty = emptyStats();
  if (!stats?.feeds) return empty;
  for (const f of FEEDS) {
    empty.feeds[f.id] = { ...empty.feeds[f.id], ...stats.feeds[f.id] };
  }
  return { ...empty, lastFeed: stats.lastFeed ?? null, lastError: stats.lastError ?? null };
}

function isUncertain(result) {
  return typeof result.confidence === "number" && result.confidence < UNCERTAIN_BELOW;
}

// "show", "blur" or "hide" for one post. Posts with no result yet (still
// waiting, or not English) and uncertain posts are always shown.
function actionFor(result, filters) {
  if (!result || isUncertain(result)) return "show";
  const action = filters?.[result.category];
  return FILTER_ACTIONS.includes(action) ? action : "show";
}
