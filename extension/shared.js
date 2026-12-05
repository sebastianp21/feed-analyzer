// Feed Analyzer: constants and helpers shared by the popup and the content script.
// Loaded before popup.js (popup.html) and before content.js (manifest.json).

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

// What to do with posts of each category. Saved in storage.local as "filters".
const FILTER_ACTIONS = ["show", "blur", "hide"];
const DEFAULT_FILTERS = Object.fromEntries(CATEGORIES.map((c) => [c.id, "show"]));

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
