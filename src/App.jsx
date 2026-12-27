import { useEffect, useMemo, useState } from "react";
import collegeLogo from "./assets/clg_logo.svg";

const SEM_ORDER = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"];

function semSortKey(s) {
  const idx = SEM_ORDER.indexOf(s);
  return idx === -1 ? 99 : idx;
}

function formatUpdated(iso) {
  if (!iso) return "";
  try {
    return new Date(iso).toLocaleDateString(undefined, {
      year: "numeric",
      month: "short",
      day: "numeric",
    });
  } catch {
    return "";
  }
}

export default function App() {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [view, setView] = useState("indexed"); // "indexed" | "unidentified"
  const [programme, setProgramme] = useState("");
  const [department, setDepartment] = useState("");
  const [semester, setSemester] = useState("");
  const [year, setYear] = useState("");
  const [query, setQuery] = useState("");

  useEffect(() => {
    const url = `${import.meta.env.BASE_URL}data/papers.json`;
    fetch(url)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then(setData)
      .catch((err) => setError(`Failed to load papers index (${err.message}).`));
  }, []);

  const tree = useMemo(() => data?.tree ?? {}, [data]);
  const unidentified = useMemo(() => data?.unidentified ?? [], [data]);
  const stats = data?.stats ?? {};

  const programmes = useMemo(
    () => Object.keys(tree).filter((k) => Object.keys(tree[k] || {}).length > 0).sort(),
    [tree],
  );

  const departments = useMemo(() => {
    if (!programme || !tree[programme]) return [];
    return Object.keys(tree[programme]).sort();
  }, [tree, programme]);

  const semesters = useMemo(() => {
    if (!programme || !department || !tree[programme]?.[department]) return [];
    return Object.keys(tree[programme][department]).sort((a, b) => semSortKey(a) - semSortKey(b));
  }, [tree, programme, department]);

  // Flatten filtered indexed items into clickable file-path rows
  const flatIndexed = useMemo(() => {
    const rows = [];
    const progKeys = programme ? [programme] : Object.keys(tree);
    for (const p of progKeys) {
      const deptObj = tree[p] || {};
      const deptKeys = department ? (deptObj[department] ? [department] : []) : Object.keys(deptObj);
      for (const d of deptKeys) {
        const semObj = deptObj[d] || {};
        const semKeys = semester ? (semObj[semester] ? [semester] : []) : Object.keys(semObj);
        for (const s of semKeys) {
          for (const entry of semObj[s] || []) {
            rows.push({
              key: `${p}|${d}|${s}|${entry.url}`,
              programme: p,
              department: d,
              semester: s,
              ...entry,
            });
          }
        }
      }
    }
    return rows;
  }, [tree, programme, department, semester]);

  const years = useMemo(() => {
    const set = new Set();
    for (const r of flatIndexed) {
      if (r.year && r.year !== "UNIDENTIFIED") set.add(String(r.year));
    }
    return Array.from(set).sort((a, b) => Number(b) - Number(a));
  }, [flatIndexed]);

  const visibleRows = useMemo(() => {
    const q = query.trim().toLowerCase();
    const base = view === "indexed" ? flatIndexed : unidentified;
    const filtered = base.filter((row) => {
      if (view === "indexed" && year && String(row.year) !== year) return false;
      if (!q) return true;
      const hay = `${row.path || ""} ${row.title || ""} ${row.department || ""} ${row.semester || ""} ${row.year || ""}`.toLowerCase();
      return hay.includes(q);
    });

    // Deduplicate identical URLs when viewing unfiltered paths
    if (view === "indexed" && !department) {
      const seen = new Set();
      return filtered.filter((r) => {
        if (seen.has(r.url)) return false;
        seen.add(r.url);
        return true;
      });
    }
    return filtered;
  }, [view, flatIndexed, unidentified, year, query, department]);

  const handleProgrammeChange = (val) => {
    setProgramme(val);
    setDepartment("");
    setSemester("");
    setYear("");
  };

  const handleDepartmentChange = (val) => {
    setDepartment(val);
    setSemester("");
    setYear("");
  };

  const handleSemesterChange = (val) => {
    setSemester(val);
    setYear("");
  };

  return (
    <div className="app-container">
      <header className="vce-header">
        <img src={collegeLogo} alt="VCE Logo" className="vce-header-logo" />
        <div>
          <h1 className="vce-header-title">Question Papers</h1>
          <p className="vce-header-sub">
            Vasavi College of Engineering
            {data?.generated_at ? ` · Updated ${formatUpdated(data.generated_at)}` : ""}
          </p>
        </div>
      </header>

      <section className="filters-panel" aria-label="Filters">
        {view === "indexed" && (
          <div className="filters-grid">
            <select
              className="vce-select"
              value={programme}
              onChange={(e) => handleProgrammeChange(e.target.value)}
              aria-label="Programme"
            >
              <option value="">All Programmes</option>
              {programmes.map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>

            <select
              className="vce-select"
              value={department}
              onChange={(e) => handleDepartmentChange(e.target.value)}
              disabled={!programme}
              aria-label="Department"
            >
              <option value="">All Departments</option>
              {departments.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>

            <select
              className="vce-select"
              value={semester}
              onChange={(e) => handleSemesterChange(e.target.value)}
              disabled={!department}
              aria-label="Semester"
            >
              <option value="">All Semesters</option>
              {semesters.map((s) => (
                <option key={s} value={s}>
                  Sem {s}
                </option>
              ))}
            </select>

            <select
              className="vce-select"
              value={year}
              onChange={(e) => setYear(e.target.value)}
              aria-label="Year"
            >
              <option value="">All Years</option>
              {years.map((y) => (
                <option key={y} value={y}>
                  {y}
                </option>
              ))}
            </select>
          </div>
        )}

        <input
          type="search"
          className="vce-search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search file path, subject, department, or year..."
          aria-label="Search papers"
        />
      </section>

      <div className="list-meta">
        <span>
          {error
            ? error
            : !data
              ? "Loading index..."
              : `${visibleRows.length} ${visibleRows.length === 1 ? "link" : "links"}`}
        </span>

        {unidentified.length > 0 && (
          <div className="tab-toggle" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={view === "indexed"}
              className={`tab-btn ${view === "indexed" ? "active" : ""}`}
              onClick={() => setView("indexed")}
            >
              Indexed ({stats.published_entries ?? 0})
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={view === "unidentified"}
              className={`tab-btn ${view === "unidentified" ? "active" : ""}`}
              onClick={() => setView("unidentified")}
            >
              Unidentified ({unidentified.length})
            </button>
          </div>
        )}
      </div>

      {error ? (
        <div className="empty-state">{error}</div>
      ) : !data ? (
        <div className="empty-state">Loading question paper index...</div>
      ) : visibleRows.length === 0 ? (
        <div className="empty-state">
          {(stats.published_entries ?? 0) === 0 && view === "indexed"
            ? "No papers published yet. Run Phase 1 to populate data/papers.json."
            : "No matching PDF links found."}
        </div>
      ) : (
        <ul className="paper-list">
          {visibleRows.map((row) => (
            <li key={row.key || row.url} className="paper-row">
              <a
                href={row.url}
                target="_blank"
                rel="noopener noreferrer"
                className="paper-link"
              >
                <span className="paper-path">{row.path || row.title}</span>
                <span className="paper-tag">
                  {view === "indexed"
                    ? `${row.programme} · ${row.department} · Sem ${row.semester}${row.year ? ` · ${row.year}` : ""}`
                    : "Unidentified"}
                </span>
              </a>
            </li>
          ))}
        </ul>
      )}

      {(stats.needs_vision > 0 || stats.vision_in_progress > 0) && (
        <p className="footer-note">
          {(stats.needs_vision || 0) + (stats.vision_in_progress || 0)} bundled/unclear PDF(s) queued for Phase 2 vision scanning.
        </p>
      )}
    </div>
  );
}
