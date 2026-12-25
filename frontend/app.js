/* Churn Predictor UI. Plain React (no build step); served by FastAPI at /ui. */
const { useEffect, useMemo, useRef, useState } = React;
const h = React.createElement;

const PAGE_SIZE = 25;
const TOP_MEASURES = 15;
const MAX_USERS = 50000; // server-side cap on /users
const HIGH_CUTOFF = 0.7; // matches ModelConfig.high_risk_threshold

const TABS = [
  ["import", "Import"],
  ["dashboard", "Risk dashboard"],
  ["user", "User detail"],
  ["insights", "Insights"],
];

/* ---------- Metric names and units ---------- */

// key: [label, format, explanation]
const METRICS = {
  total_sessions: ["Total sessions", "count", "Sessions in the analysis window"],
  sessions_per_day: ["Sessions per day", "dec", "Total sessions divided by days in the window"],
  recency_days: ["Days since last session", "dec1", "Counted back from the end of the window"],
  session_count_last_7d: ["Sessions, last 7 days", "dec1", ""],
  session_count_last_30d: ["Sessions, last 30 days", "dec1", ""],
  decay_session_frequency: ["Recent session frequency", "dec", "Sessions per day, with recent days weighted more"],
  avg_session_length: ["Average session length", "sec", ""],
  decay_avg_length: ["Recent session length", "sec", "Average length, with recent sessions weighted more"],
  avg_session_events: ["Average events per session", "dec1", ""],
  decay_avg_events: ["Recent events per session", "dec1", "Average events, with recent sessions weighted more"],
  engagement_rate: ["Engagement rate", "dec", "Events relative to session length"],
  std_session_length: ["Session length variation", "sec", "Standard deviation of session length"],
  engagement_volatility: ["Session length volatility", "sec", "Currently calculated the same way as session length variation"],
  std_session_events: ["Session events variation", "dec", "Standard deviation of events per session"],
  events_volatility: ["Session events volatility", "dec", "Currently calculated the same way as session events variation"],
  session_gap_mean_days: ["Average gap between sessions", "days", ""],
  session_gap_var_days: ["Gap variability", "dec", "Variance of the days between sessions"],
  weekend_weekday_ratio: ["Weekend to weekday ratio", "dec", "Weekend sessions relative to weekday sessions"],
  day_of_week_entropy: ["Day-of-week spread", "dec", "Higher means activity is spread more evenly across the week"],
  consistency_score: ["Length consistency", "dec", "Higher means session lengths vary less"],
  consistency_score_expanded: ["Overall consistency", "dec", "Higher means more regular behavior"],
  length_trend: ["Session length trend", "change", "Later half of the window compared with the earlier half"],
  frequency_trend: ["Session frequency trend", "change", "Later half of the window compared with the earlier half"],
  feature_breadth: ["Features used", "dec1", "Number of different features used"],
  feature_depth_total: ["Total feature uses", "dec1", ""],
  core_feature_adoption_rate: ["Core feature adoption", "dec", "Share of core features used"],
  feature_dropoff_count: ["Features dropped", "dec1", "Features used earlier but not recently"],
  feature_usage_entropy: ["Feature usage spread", "dec", "Higher means use is spread across more features"],
};

const METRIC_GROUPS = [
  ["Activity", ["total_sessions", "recency_days", "session_count_last_7d", "session_count_last_30d"]],
  ["Engagement", ["avg_session_length", "avg_session_events", "engagement_rate"]],
  ["Trend", ["length_trend", "frequency_trend"]],
  ["Regularity", ["std_session_length", "std_session_events", "session_gap_mean_days", "consistency_score_expanded"]],
  ["Feature usage", ["feature_breadth", "feature_depth_total", "feature_dropoff_count"]],
];

// These pairs hold the same numbers, so sentences should name only one of each.
const SAME_AS = { engagement_volatility: "std_session_length", events_volatility: "std_session_events" };

const metricLabel = (key) => (METRICS[key] ? METRICS[key][0] : key.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase()));
const metricHelp = (key) => (METRICS[key] ? METRICS[key][2] : "");

/* ---------- Formatting ---------- */

const num = (x, digits = 0) =>
  Number(x).toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const pct = (p) => num(p * 100, 1) + "%";
const signed = (x, digits) => (x > 0 ? "+" : x < 0 ? "\u2212" : "") + num(Math.abs(x), digits);
const plural = (n, word) => `${num(n)} ${word}${n === 1 ? "" : "s"}`;

function fmtMetric(key, value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "\u2013";
  const v = Number(value);
  switch (METRICS[key] ? METRICS[key][1] : "dec") {
    case "count": return num(v, Number.isInteger(v) ? 0 : 1);
    case "dec1": return num(v, Number.isInteger(v) ? 0 : 1);
    case "sec": return num(v, 1) + " sec";
    case "days": return num(v, 1) + " days";
    case "change": return signed(v * 100, 1) + "%";
    default: return num(v, 2);
  }
}

function fmtDay(iso, withYear) {
  const d = new Date(iso + "T00:00:00Z");
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleDateString("en-US", { month: "short", day: "numeric", year: withYear ? "numeric" : undefined, timeZone: "UTC" });
}
const ymdToIso = (n) => String(n).replace(/^(\d{4})(\d{2})(\d{2})$/, "$1-$2-$3");
function fmtWindow(summary) {
  if (!summary || !summary.observationStart || !summary.observationEnd) return "All dates";
  return `${fmtDay(ymdToIso(summary.observationStart), true)} to ${fmtDay(ymdToIso(summary.observationEnd), true)}`;
}

/* ---------- Server and storage ---------- */

async function request(path, body) {
  let res;
  try {
    res = await fetch(path, body && {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("Can't reach the server. Check that the backend is still running.");
  }
  const text = await res.text();
  let json = null;
  try { json = JSON.parse(text); } catch { /* not JSON */ }
  if (!res.ok) {
    const detail = json && json.detail;
    throw new Error(typeof detail === "string" ? detail : `The server returned an error (HTTP ${res.status}).`);
  }
  return json;
}

function recall(key) { try { return localStorage.getItem("churn." + key) || ""; } catch { return ""; } }
function remember(key, value) { try { localStorage.setItem("churn." + key, value); } catch { /* storage blocked */ } }

// Windows "Copy as path" wraps the path in quotes.
const cleanPath = (p) => p.trim().replace(/^(["'])(.*)\1$/, "$2");

/* ---------- Shared components ---------- */

const ICONS = {
  logo: "M2 12.5 6 8l3 2.5L14 4M10 4h4v4",
  check: "M3 8.5 6.5 12 13 4.5",
  cross: "M4 4l8 8M12 4l-8 8",
  info: "M8 7.2v4M8 4.8v.1M14.2 8A6.2 6.2 0 1 1 1.8 8a6.2 6.2 0 0 1 12.4 0Z",
  alert: "M8 6v3.4M8 11.6v.1M8 1.8 14.8 13.8H1.2Z",
  left: "M10 3 5 8l5 5",
  right: "M6 3l5 5-5 5",
  up: "M8 13V3M4 7l4-4 4 4",
  down: "M8 3v10M4 9l4 4 4-4",
  sun: "M8 1v1.6M8 13.4V15M1 8h1.6M13.4 8H15M3 3l1.1 1.1M11.9 11.9 13 13M13 3l-1.1 1.1M4.1 11.9 3 13M11 8a3 3 0 1 1-6 0 3 3 0 0 1 6 0Z",
  moon: "M13.5 9.8A6 6 0 0 1 6.2 2.5 6 6 0 1 0 13.5 9.8Z",
  data: "M2.5 4c0-1.2 2.5-2 5.5-2s5.5.8 5.5 2-2.5 2-5.5 2-5.5-.8-5.5-2Zm0 0v8c0 1.2 2.5 2 5.5 2s5.5-.8 5.5-2V4M2.5 8c0 1.2 2.5 2 5.5 2s5.5-.8 5.5-2",
};
const SHAPES = { High: "M8 1.5 15.2 14H.8Z", Medium: "M8 1 15 8l-7 7-7-7Z", Low: "M14 8A6 6 0 1 1 2 8a6 6 0 0 1 12 0Z" };

function Icon({ name, className = "" }) {
  return h("svg", { className: `icon ${className}`, viewBox: "0 0 16 16", fill: "none", stroke: "currentColor", strokeWidth: 1.6, strokeLinecap: "round", strokeLinejoin: "round", "aria-hidden": true },
    h("path", { d: ICONS[name] }));
}
function TierShape({ tier }) {
  return h("svg", { className: `icon c-${tier.toLowerCase()}`, viewBox: "0 0 16 16", fill: "currentColor", "aria-hidden": true },
    h("path", { d: SHAPES[tier] }));
}
function TierTag({ tier }) {
  return h("span", { className: `tag ${tier.toLowerCase()}` }, h(TierShape, { tier }), tier);
}

function PageHead({ title, text, children }) {
  return h("header", { className: "page-head" },
    h("div", null, h("h1", null, title), h("p", null, text)),
    children && h("div", { className: "actions" }, children));
}
function Card({ title, text, action, children }) {
  return h("section", { className: "card" },
    title && h("div", { className: "card-head" },
      h("div", null, h("h2", null, title), text && h("p", null, text)), action),
    children);
}
function Stat({ label, value, note, tier }) {
  return h("div", { className: "card stat" },
    h("div", { className: "stat-label" }, tier && h(TierShape, { tier }), label),
    h("div", { className: "stat-value" }, value),
    h("div", { className: "stat-note" }, note));
}
function Notice({ error, children }) {
  return h("div", { className: `notice ${error ? "error" : ""}`, role: error ? "alert" : undefined },
    h(Icon, { name: error ? "alert" : "info", className: error ? "c-high" : "c-muted" }), h("div", null, children));
}
function Empty({ icon = "data", title, text, children }) {
  return h("section", { className: "card empty" }, h(Icon, { name: icon }), h("h2", null, title), h("p", null, text), children);
}
function Facts({ rows }) {
  return h("dl", { className: "facts" }, rows.map(([k, v]) => h("div", { key: k }, h("dt", null, k), h("dd", null, v))));
}

/* One gate for every results tab, so "no run", "running" and "failed" always look the same. */
function ResultsGate({ run, goImport, children }) {
  const { job, jobId, results, loadError } = run;
  if (!jobId) {
    return h(Empty, { title: "No results yet", text: "Choose a database and run an analysis to see churn risk here." },
      h("button", { className: "btn primary", onClick: goImport }, "Go to Import"));
  }
  if (job && job.status === "failed") {
    const [first, ...rest] = (job.error || "Unknown error").split("\n");
    return h("section", { className: "card" },
      h("div", { className: "form" },
        h(Notice, { error: true }, h("b", null, "The analysis failed. "), first,
          rest.join("").trim() && h("details", null, h("summary", null, "Technical details"), h("pre", null, rest.join("\n")))),
        h("div", null, h("button", { className: "btn", onClick: goImport }, "Back to Import"))));
  }
  if (loadError) return h(Notice, { error: true }, loadError);
  if (!results) {
    const p = Math.round(((job && job.progress) || 0) * 100);
    const done = job && job.status === "succeeded";
    return h(Empty, { title: done ? "Loading results" : "Analysis in progress", text: "Training the model and scoring every user. You can switch tabs while this runs." },
      h("div", { className: "progress", role: "progressbar", "aria-label": "Analysis progress", "aria-valuenow": p, "aria-valuemin": 0, "aria-valuemax": 100 },
        h("i", { style: { width: p + "%" } })),
      h("span", { className: "muted small num" }, p + "%"));
  }
  return children(results);
}

/* ---------- App ---------- */

function App() {
  const [tab, setTab] = useState("import");
  const [theme, setTheme] = useState(document.documentElement.dataset.theme);
  const [jobId, setJobId] = useState("");
  const [runPath, setRunPath] = useState("");
  const [job, setJob] = useState(null);
  const [results, setResults] = useState(null);
  const [loadError, setLoadError] = useState("");
  const [userId, setUserId] = useState(null);
  // Kept here so the list looks the same when you come back from a user.
  const [filters, setFilters] = useState({ tier: "All", search: "", min: "", desc: true, page: 0 });

  function toggleTheme() {
    const next = theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    remember("theme", next);
    setTheme(next);
  }
  function goTo(t) { setTab(t); window.scrollTo(0, 0); }

  function onStarted(id, path) {
    setJob(null); setResults(null); setLoadError(""); setUserId(null);
    setFilters({ tier: "All", search: "", min: "", desc: true, page: 0 });
    setRunPath(path); setJobId(id);
    goTo("dashboard");
  }

  // Poll until the job finishes, then load its results once.
  useEffect(() => {
    if (!jobId) return;
    let cancelled = false, timer = null, failures = 0;
    const tick = async () => {
      let status;
      try {
        status = await request(`/analysis/jobs/${jobId}`);
        failures = 0;
      } catch (e) {
        if (cancelled) return;
        if (++failures >= 3) { setLoadError(e.message); return; }
      }
      if (cancelled) return;
      if (status) setJob(status);
      if (status && status.status === "failed") return;
      if (status && status.status === "succeeded") {
        try {
          const [u, a] = await Promise.all([
            request(`/analysis/${jobId}/users?top=${MAX_USERS}&threshold=0`),
            request(`/analysis/${jobId}/aggregates`),
          ]);
          if (cancelled) return;
          const groups = {};
          a.groups.forEach((g) => { groups[g.name] = g; });
          setResults({ users: u.users, groups, importance: a.globalFeatureImportance || [], summary: status.summary });
        } catch (e) {
          if (!cancelled) setLoadError(e.message);
        }
        return;
      }
      timer = setTimeout(tick, 1000);
    };
    tick();
    return () => { cancelled = true; clearTimeout(timer); };
  }, [jobId]);

  const run = { jobId, job, results, loadError, path: runPath };
  const goImport = () => goTo("import");
  const openUser = (id) => { setUserId(id); goTo("user"); };
  const shared = { run, goImport, openUser };

  return h(React.Fragment, null,
    h("div", { className: "appbar" },
      h("div", { className: "appbar-inner" },
        h("div", { className: "brand" }, h(Icon, { name: "logo" }), "Churn Predictor"),
        h("nav", { className: "nav", "aria-label": "Main" },
          TABS.map(([key, label]) => h("button", { key, "aria-current": tab === key ? "page" : undefined, onClick: () => goTo(key) }, label))),
        h("button", { className: "btn quiet icon-only", onClick: toggleTheme, "aria-label": `Switch to ${theme === "dark" ? "light" : "dark"} theme`, title: `Switch to ${theme === "dark" ? "light" : "dark"} theme` },
          h(Icon, { name: theme === "dark" ? "sun" : "moon" })))),
    // Import stays mounted so its form and check results survive tab changes.
    h("main", { className: "page", hidden: tab !== "import", style: tab !== "import" ? { display: "none" } : undefined },
      h(ImportPage, { run, onStarted, goTo })),
    tab !== "import" && h("main", { className: "page" },
      tab === "dashboard" && h(DashboardPage, { ...shared, filters, setFilters }),
      tab === "user" && h(UserPage, { ...shared, userId, theme, goList: () => goTo("dashboard") }),
      tab === "insights" && h(InsightsPage, shared)));
}

/* ---------- Import ---------- */

function ImportPage({ run, onStarted, goTo }) {
  const [path, setPath] = useState(() => recall("dbPath"));
  const [cutoff, setCutoff] = useState("40");
  const [check, setCheck] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState("");

  const cutoffNum = Number(cutoff);
  const cutoffOk = cutoff !== "" && cutoffNum >= 1 && cutoffNum <= HIGH_CUTOFF * 100;
  const running = run.jobId && !run.loadError && (!run.job || ["queued", "running"].includes(run.job.status));

  async function submit(kind) {
    const dbPath = cleanPath(path);
    setPath(dbPath); setError(""); setBusy(kind);
    try {
      if (kind === "check") {
        setCheck(null);
        setCheck(await request("/db/validate", { dbPath }));
        remember("dbPath", dbPath);
      } else {
        const out = await request("/analysis/run", { dbPath, threshold: cutoffNum / 100 });
        remember("dbPath", dbPath);
        onStarted(out.jobId, dbPath);
      }
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  }

  const caps = check && check.capabilities;
  const checks = caps && [
    [caps.hasSessionsTable, "Sessions", "Required. Session dates, lengths and events.", true],
    [caps.hasChurnLabels, "Churn labels", "Lets the model learn from past churn and explain its scores."],
    [caps.hasFeatureUsageTable, "Feature usage", "Adds measures of which features people use, if the table has data."],
  ];

  return h(React.Fragment, null,
    h(PageHead, { title: "Import", text: "Choose a SQLite database of user sessions and score every user for churn risk." }),
    h("div", { className: "cols" },
      h(Card, { title: "Database", text: "The file must be on the computer running this app." },
        h("form", { className: "form", onSubmit: (e) => { e.preventDefault(); if (path.trim() && cutoffOk && !busy && !running) submit("run"); } },
          h("div", { className: "field" },
            h("label", { htmlFor: "path" }, "File path"),
            h("input", { id: "path", value: path, spellCheck: false, autoComplete: "off", placeholder: "C:\\data\\app_usage.db", onChange: (e) => { setPath(e.target.value); setCheck(null); setError(""); } })),
          h("div", { className: "field" },
            h("label", { htmlFor: "cutoff" }, "Medium risk starts at"),
            h("div", { className: "suffix" },
              h("input", { id: "cutoff", type: "number", min: 1, max: HIGH_CUTOFF * 100, step: 1, value: cutoff, "aria-describedby": "cutoff-help", "aria-invalid": !cutoffOk, onChange: (e) => setCutoff(e.target.value) }), h("span", null, "%")),
            h("div", { className: "help", id: "cutoff-help" }, cutoffOk
              ? `Users from ${cutoff}% up to 70% are medium risk. 70% and above is always high.`
              : "Enter a number from 1 to 70.")),
          error && h(Notice, { error: true }, error),
          h("div", { className: "actions" },
            h("button", { className: "btn primary", type: "submit", disabled: !path.trim() || !cutoffOk || !!busy || running }, running ? "Analysis running" : busy === "run" ? "Starting" : "Run analysis"),
            h("button", { className: "btn", type: "button", disabled: !path.trim() || !!busy, onClick: () => submit("check") }, busy === "check" ? "Checking" : "Check database")))),
      h(Card, { title: "Database check", text: "What was found, and what each part adds to the analysis." },
        checks
          ? h(React.Fragment, null,
              h("ul", { className: "checks" }, checks.map(([ok, name, text, required]) =>
                h("li", { key: name },
                  h(Icon, { name: ok ? "check" : "cross", className: ok ? "c-low" : required ? "c-high" : "c-muted" }),
                  h("div", null, h("b", null, name), h("div", { className: "muted small" }, text)),
                  h("span", { className: "muted small" }, ok ? "Found" : "Not found")))),
              h("details", null, h("summary", null, `Show all ${plural(check.tables.length, "table")}`),
                h("div", { className: "scroll" }, h(Facts, { rows: check.tables.map((t) => [t.name, plural(t.columns.length, "column")]) }))))
          : h("p", { className: "muted" }, "Select \u201cCheck database\u201d to confirm the file has the right tables. This step is optional."))),
    run.results && h(Card, {
      title: "Latest analysis",
      action: h("button", { className: "btn", onClick: () => goTo("dashboard") }, "View results"),
    }, h(Facts, { rows: [
      ["Database", run.path],
      ["Users scored", num(run.results.summary.usersScored)],
      ["Period analyzed", fmtWindow(run.results.summary)],
      ["Measures used", num(run.results.summary.featuresUsed.length)],
    ] })));
}

/* ---------- Risk dashboard ---------- */

function DashboardPage({ run, goImport, openUser, filters, setFilters }) {
  return h(React.Fragment, null,
    h(PageHead, { title: "Risk dashboard", text: run.results ? `Activity from ${fmtWindow(run.results.summary)}` : "Every user, ranked by how likely they are to churn." }),
    h(ResultsGate, { run, goImport }, (r) => h(DashboardBody, { r, openUser, filters, setFilters })));
}

function DashboardBody({ r, openUser, filters, setFilters }) {
  const { tier, search, min, desc, page } = filters;
  const set = (patch) => setFilters({ ...filters, page: 0, ...patch });
  const total = r.groups.AllUsers.count;
  const count = (t) => r.groups[t + "Risk"].count;
  const share = (t) => (total ? pct(count(t) / total) : "0%") + " of users";

  const rows = useMemo(() => {
    const floor = min === "" ? 0 : Number(min) / 100;
    const out = r.users.filter((u) =>
      (tier === "All" || u.riskTier === tier) && u.churnProbability >= floor && String(u.userId).includes(search.trim()));
    return desc ? out : out.reverse();
  }, [r, tier, search, min, desc]);
  const pages = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
  const shown = rows.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
  const filtered = tier !== "All" || search || min !== "";

  return h(React.Fragment, null,
    h("div", { className: "stats" },
      h(Stat, { label: "Users scored", value: num(total), note: `${pct(r.groups.AllUsers.metricsMean.churnProbability || 0)} average risk` }),
      ["High", "Medium", "Low"].map((t) => h(Stat, { key: t, tier: t, label: `${t} risk`, value: num(count(t)), note: share(t) }))),
    h(Card, { title: "Users by risk", text: "Select a user to see what is driving their score." },
      h("div", { className: "filters" },
        h("div", { className: "segmented", role: "group", "aria-label": "Risk level" },
          ["All", "High", "Medium", "Low"].map((t) => h("button", { key: t, "aria-pressed": tier === t, onClick: () => set({ tier: t }) }, t))),
        h("div", { className: "field search" },
          h("label", { htmlFor: "search" }, "User ID"),
          h("input", { id: "search", inputMode: "numeric", placeholder: "Search", value: search, onChange: (e) => set({ search: e.target.value }) })),
        h("div", { className: "field" },
          h("label", { htmlFor: "min" }, "Minimum risk"),
          h("div", { className: "suffix" },
            h("input", { id: "min", type: "number", min: 0, max: 100, step: 5, placeholder: "0", value: min, onChange: (e) => set({ min: e.target.value }) }), h("span", null, "%"))),
        filtered && h("button", { className: "btn quiet", onClick: () => set({ tier: "All", search: "", min: "" }) }, "Clear filters")),
      total > r.users.length && h(Notice, null, `Showing the ${num(r.users.length)} highest-risk users out of ${num(total)}.`),
      rows.length === 0
        ? h("p", { className: "muted", style: { padding: "28px 0", textAlign: "center" } }, "No users match these filters.")
        : h(React.Fragment, null,
            h("div", { className: "table-wrap" }, h("table", null,
              h("thead", null, h("tr", null,
                h("th", { scope: "col" }, "User"),
                h("th", { scope: "col", style: { width: "58%" }, "aria-sort": desc ? "descending" : "ascending" },
                  h("button", { className: "btn-sort", onClick: () => set({ desc: !desc }) }, "Churn risk", h(Icon, { name: desc ? "down" : "up" }))),
                h("th", { scope: "col" }, "Level"),
                h("th", null, h("span", { className: "sr-only" }, "Open")))),
              h("tbody", null, shown.map((u) =>
                h("tr", { key: u.userId, className: "clickable", onClick: () => openUser(u.userId) },
                  h("td", { className: "num" }, h("button", { className: "link", "aria-label": `Open user ${u.userId}` }, u.userId)),
                  h("td", null, h("div", { className: "meter-cell" },
                    h("span", { className: "num" }, pct(u.churnProbability)),
                    h("div", { className: "meter", "aria-hidden": true }, h("i", { style: { width: u.churnProbability * 100 + "%" } })))),
                  h("td", null, h(TierTag, { tier: u.riskTier })),
                  h("td", { className: "go" }, h(Icon, { name: "right", className: "c-muted" }))))))),
            h("div", { className: "table-foot" },
              h("span", { className: "muted small num", "aria-live": "polite" }, `${num(page * PAGE_SIZE + 1)} to ${num(page * PAGE_SIZE + shown.length)} of ${plural(rows.length, "user")}`),
              h("div", { className: "actions" },
                h("button", { className: "btn", disabled: page === 0, onClick: () => set({ page: page - 1 }) }, "Previous"),
                h("button", { className: "btn", disabled: page >= pages - 1, onClick: () => set({ page: page + 1 }) }, "Next"))))));
}

/* ---------- User detail ---------- */

function UserPage({ run, goImport, openUser, userId, theme, goList }) {
  const [jump, setJump] = useState("");
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const { jobId, results } = run;

  useEffect(() => {
    setData(null); setError(""); setJump("");
    if (!jobId || !results || userId === null) return;
    let cancelled = false;
    const base = `/analysis/${jobId}/users/${userId}`;
    Promise.all([request(base), request(base + "/explain"), request(base + "/timeseries")])
      .then(([details, explain, series]) => { if (!cancelled) setData({ details, explain, points: series.points }); })
      .catch((e) => { if (!cancelled) setError(e.message === "User not found in results." ? `There is no user ${userId} in this analysis.` : e.message); });
    return () => { cancelled = true; };
  }, [jobId, results, userId]);

  return h(React.Fragment, null,
    h(PageHead, { title: userId === null ? "User detail" : `User ${userId}`, text: "One user\u2019s risk, what drives it, and how they use the app." },
      results && h("form", { className: "actions", onSubmit: (e) => { e.preventDefault(); if (/^\d+$/.test(jump.trim())) openUser(Number(jump)); } },
        h("input", { style: { width: 130 }, "aria-label": "User ID", inputMode: "numeric", placeholder: "User ID", value: jump, onChange: (e) => setJump(e.target.value) }),
        h("button", { className: "btn", disabled: !/^\d+$/.test(jump.trim()) }, "Open"),
        userId !== null && h("button", { className: "btn", type: "button", onClick: goList }, h(Icon, { name: "left" }), "All users"))),
    h(ResultsGate, { run, goImport }, (r) =>
      userId === null
        ? h(Empty, { title: "No user selected", text: "Pick someone from the risk dashboard, or enter a user ID above." },
            h("button", { className: "btn primary", onClick: goList }, "Go to risk dashboard"))
        : error ? h(Notice, { error: true }, error)
        : !data ? h(Empty, { title: "Loading user", text: "Fetching their score and activity." })
        : h(UserBody, { r, data, theme })));
}

function UserBody({ r, data, theme }) {
  const { details, explain, points } = data;
  const avg = r.groups.AllUsers.metricsMean;
  const low = r.groups.LowRisk;
  const risk = details.churnProbability;
  const raising = [...new Set(explain.topFactors.filter((f) => f.shapValue > 0).map((f) => SAME_AS[f.featureKey] || f.featureKey))]
    .slice(0, 3).map((k) => metricLabel(k).toLowerCase());
  const list = raising.length > 1 ? raising.slice(0, -1).join(", ") + " and " + raising[raising.length - 1] : raising[0];
  const active = points.filter((p) => p.sessionEvents > 0 || p.sessionLength > 0).length;

  return h(React.Fragment, null,
    h("section", { className: "card score" },
      h("div", null, h("h3", null, "Churn risk"), h("div", { className: "score-value" }, pct(risk)), h(TierTag, { tier: details.riskTier })),
      h("div", { className: "score-text" },
        h("p", null, explain.topFactors.length === 0
          ? "Score drivers aren\u2019t available for this run."
          : list ? `The biggest factors raising this score are ${list}.` : "None of the main factors are raising this user\u2019s score."),
        h("p", { className: "muted" }, `The average across all users is ${pct(avg.churnProbability || 0)}. This user was active on ${active} of ${plural(points.length, "day")}.`))),
    h("div", { className: "cols" },
      h(Card, { title: "What drives this score", text: "This user\u2019s value for each measure, and how far it moved the score." },
        explain.topFactors.length === 0
          ? h(Notice, null, "This needs churn labels in the database and the SHAP package installed.")
          : h(DriverBars, { factors: explain.topFactors })),
      h(Card, { title: "Compared with other users", text: "This user against the averages." },
        h(MetricTable, { r, columns: [
          ["This user", (k) => details.metrics[k]],
          ["Low risk", (k) => (low.count ? low.metricsMean[k] : null)],
          ["All users", (k) => avg[k]],
        ] }))),
    h("div", { className: "cols" },
      h(Card, { title: "Session length by day", text: "Average seconds per session. Gaps are days with no activity." },
        h(DailyChart, { points, field: "sessionLength", unit: "sec", theme })),
      h(Card, { title: "Session events by day", text: "Average events per session. Gaps are days with no activity." },
        h(DailyChart, { points, field: "sessionEvents", unit: "events", theme }))));
}

function DriverBars({ factors }) {
  const max = Math.max(...factors.map((f) => Math.abs(f.shapValue)), 1e-9);
  const hasLower = factors.some((f) => f.shapValue < 0);
  const hasRaise = factors.some((f) => f.shapValue > 0);
  const zero = hasLower ? (hasRaise ? 50 : 100) : 0;
  const span = hasLower && hasRaise ? 50 : 100;
  return h(React.Fragment, null,
    h("div", { className: "legend" },
      h("span", null, h("i", { style: { background: "var(--raise)" } }), "Raises risk"),
      h("span", null, h("i", { style: { background: "var(--lower)" } }), "Lowers risk")),
    h("div", { className: "bars" }, factors.map((f) => {
      const up = f.shapValue > 0;
      const w = (Math.abs(f.shapValue) / max) * span;
      return h("div", { key: f.featureKey, className: "bar-row two-line", title: `${metricLabel(f.featureKey)}: ${fmtMetric(f.featureKey, f.featureValue)}${metricHelp(f.featureKey) ? "\n" + metricHelp(f.featureKey) : ""}` },
        h("div", null, metricLabel(f.featureKey), h("div", { className: "muted small num" }, fmtMetric(f.featureKey, f.featureValue))),
        h("div", { className: "bar-track" },
          h("div", { className: "bar-axis", style: { left: zero + "%" } }),
          h("div", { className: `bar-fill ${up ? "raise" : "lower"}`, style: { width: w + "%", left: (up ? zero : zero - w) + "%" } })),
        h("div", { className: "num" }, signed(f.shapValue, 2)));
    })));
}

/* The same grouped comparison table on User detail and Insights. */
function MetricTable({ r, columns }) {
  const used = new Set(r.summary.featuresUsed);
  // Usage metrics are dropped from the model when the database has no usage data; hide them too.
  const groups = METRIC_GROUPS
    .map(([name, keys]) => [name, name === "Feature usage" ? keys.filter((k) => used.has(k)) : keys])
    .filter(([, keys]) => keys.length);
  return h("div", { className: "table-wrap" }, h("table", null,
    h("thead", null, h("tr", null, h("th", { scope: "col" }, "Measure"), columns.map(([label]) => h("th", { key: label, scope: "col", className: "right" }, label)))),
    groups.map(([name, keys]) => h("tbody", { key: name },
      h("tr", { className: "group" }, h("th", { colSpan: columns.length + 1, scope: "rowgroup" }, name)),
      keys.map((k) => h("tr", { key: k },
        h("th", { scope: "row", title: metricHelp(k) || undefined }, metricLabel(k)),
        columns.map(([label, get]) => h("td", { key: label, className: "right num" }, fmtMetric(k, get(k))))))))));
}

function DailyChart({ points, field, unit, theme }) {
  const ref = useRef(null);
  useEffect(() => {
    if (!ref.current || !window.Chart) return;
    const css = getComputedStyle(document.documentElement);
    const c = (name) => css.getPropertyValue(name).trim();
    const chart = new Chart(ref.current, {
      type: "bar",
      data: {
        labels: points.map((p) => p.date),
        datasets: [{ data: points.map((p) => p[field]), backgroundColor: c("--series"), maxBarThickness: 24, categoryPercentage: 1, barPercentage: 0.72, borderRadius: 3 }],
      },
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        interaction: { mode: "index", intersect: false },
        font: { family: "system-ui, sans-serif" },
        plugins: {
          legend: { display: false },
          tooltip: {
            displayColors: false, backgroundColor: c("--surface"), borderColor: c("--line-strong"), borderWidth: 1,
            titleColor: c("--ink"), bodyColor: c("--ink-2"), titleFont: { size: 14, weight: 600 }, padding: 10,
            callbacks: {
              title: (items) => (items[0].raw ? `${num(items[0].raw, Number.isInteger(items[0].raw) ? 0 : 1)} ${unit}` : "No activity"),
              label: (item) => fmtDay(item.label, true),
            },
          },
        },
        scales: {
          x: { grid: { display: false }, border: { color: c("--line-strong") }, ticks: { color: c("--ink-2"), maxRotation: 0, autoSkip: true, autoSkipPadding: 24, callback(v) { return fmtDay(this.getLabelForValue(v)); } } },
          y: { beginAtZero: true, border: { display: false }, grid: { color: c("--line") }, ticks: { color: c("--ink-2"), maxTicksLimit: 5 } },
        },
      },
    });
    return () => chart.destroy();
  }, [points, field, unit, theme]);

  if (points.length === 0) return h("p", { className: "muted" }, "No sessions recorded.");
  const peak = points.reduce((a, b) => (b[field] > a[field] ? b : a));
  return h(React.Fragment, null,
    h("div", { className: "chart" }, h("canvas", { ref, role: "img", "aria-label": `Daily bar chart. Peak ${num(peak[field], 1)} ${unit} on ${fmtDay(peak.date, true)}. Values are in the table below.` })),
    h("details", null, h("summary", null, "Show daily values"),
      h("div", { className: "scroll", tabIndex: 0 }, h("table", null,
        h("thead", null, h("tr", null, h("th", { scope: "col" }, "Date"), h("th", { scope: "col", className: "right" }, unit === "sec" ? "Seconds" : "Events"))),
        h("tbody", null, points.map((p, i) => h("tr", { key: i }, h("th", { scope: "row" }, fmtDay(p.date, true)), h("td", { className: "right num" }, p[field] ? num(p[field], Number.isInteger(p[field]) ? 0 : 1) : "No activity"))))))));
}

/* ---------- Insights ---------- */

function InsightsPage({ run, goImport }) {
  return h(React.Fragment, null,
    h(PageHead, { title: "Insights", text: "What matters most to the model, and how risk groups differ." }),
    h(ResultsGate, { run, goImport }, (r) => h(InsightsBody, { r })));
}

function InsightsBody({ r }) {
  const [all, setAll] = useState(false);
  const rows = all ? r.importance : r.importance.slice(0, TOP_MEASURES);
  const max = Math.max(...r.importance.map((x) => x.importance), 1e-9);
  const col = (name) => (k) => (r.groups[name].count ? r.groups[name].metricsMean[k] : null);
  const total = r.groups.AllUsers.count;

  return h(React.Fragment, null,
    h("div", { className: "stats" },
      h(Stat, { label: "Average risk", value: pct(r.groups.AllUsers.metricsMean.churnProbability || 0), note: `All ${plural(total, "user")}` }),
      ["High", "Medium", "Low"].map((t) => {
        const g = r.groups[t + "Risk"];
        return h(Stat, { key: t, tier: t, label: `${t} risk average`, value: g.count ? pct(g.metricsMean.churnProbability) : "\u2013", note: plural(g.count, "user") });
      })),
    h("div", { className: "cols" },
      h(Card, { title: "What matters most", text: "Average influence of each measure on the score, across all users." },
        r.importance.length === 0
          ? h(Notice, null, "This needs churn labels in the database and the SHAP package installed.")
          : h(React.Fragment, null,
              h("div", { className: "bars" }, rows.map((x) =>
                h("div", { key: x.featureKey, className: "bar-row", title: metricHelp(x.featureKey) || undefined },
                  h("div", null, metricLabel(x.featureKey)),
                  h("div", { className: "bar-track" }, h("div", { className: "bar-fill", style: { width: (x.importance / max) * 100 + "%" } })),
                  h("div", { className: "num" }, num(x.importance, 2))))),
              r.importance.length > TOP_MEASURES && h("button", { className: "link small", style: { marginTop: 12 }, onClick: () => setAll(!all) }, all ? `Show top ${TOP_MEASURES}` : `Show all ${r.importance.length}`))),
      h(Card, { title: "How risk groups compare", text: "Average for each group." },
        h(MetricTable, { r, columns: [["High", col("HighRisk")], ["Medium", col("MediumRisk")], ["Low", col("LowRisk")]] }))));
}

ReactDOM.createRoot(document.getElementById("root")).render(h(App));
