// Feed Analyzer popup: shows the category split of the last 50 posts,
// the server status, the show/blur/hide setting per category, and the server
// address setting. Loaded after shared.js.

const api = globalThis.browser ?? chrome;

// Same default as background.js.
const DEFAULT_SERVER_URL = "http://localhost:8000";
const HEALTH_TIMEOUT_MS = 3000;

// UNCERTAIN_BELOW, CATEGORIES, FILTER_ACTIONS, DEFAULT_FILTERS, DEFAULT_SHOW_LABELS,
// FEEDS, normalizeStats() and isUncertain() come from shared.js.

const UNCERTAIN = { id: "uncertain", label: "Uncertain" };

const $ = (id) => document.getElementById(id);

// ---------- Stats ----------

// The feed shown. Starts on the feed of the newest result; once you pick one,
// it stays while the popup is open.
let selectedFeed = null;

// For you / Following / Unknown switch, with each feed's post count.
function renderFeedSwitch(stats) {
  $("feed-switch").replaceChildren(
    ...FEEDS.map((f) => {
      const option = document.createElement("label");
      const input = document.createElement("input");
      const count = document.createElement("span");
      input.type = "radio";
      input.name = "feed";
      input.value = f.id;
      input.checked = f.id === selectedFeed;
      count.className = "count";
      count.textContent = stats.feeds[f.id].recent.length;
      option.append(input, f.label, " ", count);
      return option;
    })
  );
}

$("feed-switch").addEventListener("change", (event) => {
  selectedFeed = event.target.value;
  refresh();
});

async function renderStats() {
  const stats = normalizeStats((await api.storage.session.get("stats")).stats);
  selectedFeed ??= stats.lastFeed ?? FEEDS[0].id;
  renderFeedSwitch(stats);

  const feedLabel = FEEDS.find((f) => f.id === selectedFeed).label;
  const { recent, skipped } = stats.feeds[selectedFeed];
  const total = recent.length;

  // Count posts per category, with low-confidence results counted as uncertain.
  const counts = Object.fromEntries([...CATEGORIES, UNCERTAIN].map((c) => [c.id, 0]));
  for (const result of recent) {
    if (isUncertain(result)) counts.uncertain++;
    else if (result.category in counts) counts[result.category]++;
  }
  const confident = total - counts.uncertain;

  // Bars: share of all recent posts, so the bars (uncertain included) add up to ~100%.
  const percent = (id) => (total ? Math.round((counts[id] * 100) / total) : 0);

  // Summary line, e.g. "Mostly news (42%)": share of the confident posts only.
  if (total === 0) {
    $("summary").textContent = "No posts analyzed yet.";
    $("based-on").textContent =
      selectedFeed === "unknown"
        ? "Posts whose Home tab couldn't be detected land here."
        : `Scroll the ${feedLabel} tab on X to start.`;
  } else if (confident === 0) {
    $("summary").textContent = "Not sure yet";
    $("based-on").textContent = `All of the last ${total} English posts in ${feedLabel} were uncertain`;
  } else {
    // Ties go to the earlier category in CATEGORIES (the tie rule order).
    const top = CATEGORIES.reduce((best, c) => (counts[c.id] > counts[best.id] ? c : best));
    const topPercent = Math.round((counts[top.id] * 100) / confident);
    $("summary").textContent = `Mostly ${top.label.toLowerCase()} (${topPercent}%)`;
    $("based-on").textContent = counts.uncertain
      ? `Based on ${confident} of the last ${total} English posts in ${feedLabel} (${counts.uncertain} uncertain)`
      : `Based on the last ${total} English posts in ${feedLabel}`;
  }

  // One bar per category, then one for uncertain.
  $("bars").replaceChildren(
    ...[...CATEGORIES, UNCERTAIN].map((c) => {
      const row = document.createElement("li");
      const name = document.createElement("span");
      const track = document.createElement("div");
      const fill = document.createElement("div");
      const value = document.createElement("span");

      name.textContent = c.label;
      track.className = "track";
      fill.className = `fill fill-${c.id}`;
      fill.style.width = `${percent(c.id)}%`;
      value.className = "percent";
      value.textContent = `${percent(c.id)}%`;

      track.append(fill);
      row.append(name, track, value);
      return row;
    })
  );

  $("skipped").textContent = skipped ? `${skipped} non-English posts skipped` : "";
  return stats.lastError;
}

// ---------- Filters (show / blur / hide per category) ----------

const ACTION_LABELS = { show: "Show", blur: "Blur", hide: "Hide" };

async function getFilters() {
  const { filters } = await api.storage.local.get("filters");
  return { ...DEFAULT_FILTERS, ...filters };
}

// One row per category with three radio buttons. The content script picks up
// the change from storage and applies it to posts already on the page.
async function renderFilters() {
  const filters = await getFilters();
  $("filters").replaceChildren(
    ...CATEGORIES.map((c) => {
      const row = document.createElement("li");
      const name = document.createElement("span");
      const group = document.createElement("div");

      name.textContent = c.label;
      group.className = "segmented";
      group.setAttribute("role", "radiogroup");
      group.setAttribute("aria-label", `${c.label} posts`);

      for (const action of FILTER_ACTIONS) {
        const option = document.createElement("label");
        const input = document.createElement("input");
        input.type = "radio";
        input.name = `filter-${c.id}`;
        input.value = action;
        input.dataset.category = c.id;
        input.checked = filters[c.id] === action;
        option.append(input, ACTION_LABELS[action]);
        group.append(option);
      }

      row.append(name, group);
      return row;
    })
  );
}

$("filters").addEventListener("change", async (event) => {
  const { category } = event.target.dataset;
  if (!category) return;
  const filters = await getFilters();
  await api.storage.local.set({ filters: { ...filters, [category]: event.target.value } });
});

// ---------- Colored labels on posts (on/off) ----------

async function renderShowLabels() {
  const { showLabels } = await api.storage.local.get("showLabels");
  $("show-labels").checked = showLabels ?? DEFAULT_SHOW_LABELS;
}

// The content script picks up the change from storage and updates the page.
$("show-labels").addEventListener("change", (event) => {
  api.storage.local.set({ showLabels: event.target.checked });
});

// ---------- Server status and errors ----------

async function getServerUrl() {
  const { serverUrl } = await api.storage.local.get("serverUrl");
  return serverUrl || DEFAULT_SERVER_URL;
}

// Returns null if the server answers /health, otherwise an error message.
async function checkServer(serverUrl) {
  try {
    const response = await fetch(`${serverUrl}/health`, {
      signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS),
    });
    if (!response.ok) return `Server at ${serverUrl} answered with error ${response.status}.`;
    return null;
  } catch {
    return `Can't reach the server at ${serverUrl}. Start it with: uvicorn app.main:app --port 8000`;
  }
}

function showError(message) {
  $("error").hidden = !message;
  $("error").textContent = message ?? "";
}

async function refresh() {
  const serverUrl = await getServerUrl();
  const [lastError, healthError] = await Promise.all([renderStats(), checkServer(serverUrl)]);

  $("server-status").textContent = healthError ? "● server offline" : "● server online";
  $("server-status").className = `status ${healthError ? "bad" : "ok"}`;
  // A failed health check matters most; otherwise show the last classify error, if any.
  showError(healthError ?? (lastError ? `Last request failed: ${lastError}` : null));
}

// ---------- Settings ----------

$("settings").addEventListener("submit", async (event) => {
  event.preventDefault();
  const value = $("server-url").value.trim().replace(/\/+$/, ""); // drop trailing "/"
  const url = new URL(value);

  // The extension only has permission to talk to localhost (see manifest.json).
  if (!["localhost", "127.0.0.1"].includes(url.hostname)) {
    showError("The server address must be on localhost or 127.0.0.1.");
    return;
  }
  await api.storage.local.set({ serverUrl: value });
  refresh();
});

$("reset").addEventListener("click", () => {
  api.storage.session.set({ stats: emptyStats() });
});

// Update live while the popup is open and new results come in.
api.storage.onChanged.addListener((changes, area) => {
  if (area === "session" && changes.stats) refresh();
});

getServerUrl().then((url) => ($("server-url").value = url));
renderFilters();
renderShowLabels();
refresh();
