import { useEffect, useMemo, useState } from "react";
import collegeLogo from "./assets/clg_logo.svg";
import SmartSelect from "./components/SmartSelect";

const SEM_ORDER = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"];

function semSortKey(s) {
  const idx = SEM_ORDER.indexOf(s);
  return idx === -1 ? 99 : idx;
}

function splitPathAndName(row) {
  const rawPath = (row.path || "").replace(/^BE\//i, "");
  const slashIdx = rawPath.lastIndexOf("/");
  const folder =
    slashIdx === -1
      ? ""
      : rawPath
          .slice(0, slashIdx)
          .split("/")
          .filter(Boolean)
          .join(" / ");
  const filename =
    row.source === "vision" && row.title
      ? `${row.title}${row.pages ? ` (${row.pages})` : ""}`
      : slashIdx === -1
        ? row.title || rawPath
        : rawPath.slice(slashIdx + 1);
  return { folder, filename };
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
  const [selectedProgram, setSelectedProgram] = useState("");
  const [selectedDept, setSelectedDept] = useState("");
  const [selectedSem, setSelectedSem] = useState("");
  const [selectedYear, setSelectedYear] = useState("");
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

  const availablePrograms = useMemo(
    () =>
      Object.keys(tree)
        .filter((k) => Object.keys(tree[k] || {}).length > 0)
        .sort(),
    [tree],
  );

  const availableDepts = useMemo(() => {
    if (!selectedProgram || !tree[selectedProgram]) return [];
    return Object.keys(tree[selectedProgram]).sort();
  }, [tree, selectedProgram]);

  const availableSems = useMemo(() => {
    if (!selectedProgram || !selectedDept || !tree[selectedProgram]?.[selectedDept])
      return [];
    return Object.keys(tree[selectedProgram][selectedDept]).sort(
      (a, b) => semSortKey(a) - semSortKey(b),
    );
  }, [tree, selectedProgram, selectedDept]);

  const flatIndexed = useMemo(() => {
    const rows = [];
    const progKeys = selectedProgram ? [selectedProgram] : Object.keys(tree);
    for (const p of progKeys) {
      const deptObj = tree[p] || {};
      const deptKeys = selectedDept
        ? deptObj[selectedDept]
          ? [selectedDept]
          : []
        : Object.keys(deptObj);
      for (const d of deptKeys) {
        const semObj = deptObj[d] || {};
        const semKeys = selectedSem
          ? semObj[selectedSem]
            ? [selectedSem]
            : []
          : Object.keys(semObj);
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
  }, [tree, selectedProgram, selectedDept, selectedSem]);

  const availableYears = useMemo(() => {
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
      if (view === "indexed" && selectedYear && String(row.year) !== selectedYear)
        return false;
      if (!q) return true;
      const hay =
        `${row.path || ""} ${row.title || ""} ${row.department || ""} ${row.semester || ""} ${row.year || ""}`.toLowerCase();
      return hay.includes(q);
    });

    if (view === "indexed" && !selectedDept) {
      const seen = new Set();
      return filtered.filter((r) => {
        if (seen.has(r.url)) return false;
        seen.add(r.url);
        return true;
      });
    }
    return filtered;
  }, [view, flatIndexed, unidentified, selectedYear, query, selectedDept]);

  // Cascading handlers matching E:\sgpa-cal
  const handleProgramChange = (value) => {
    setSelectedProgram(value);
    setSelectedDept("");
    setSelectedSem("");
    setSelectedYear("");
  };

  const handleDeptChange = (value) => {
    setSelectedDept(value);
    setSelectedSem("");
    setSelectedYear("");
  };

  const handleSemChange = (value) => {
    setSelectedSem(value);
    setSelectedYear("");
  };

  return (
    <div className="vce-page">
      {/* Feedback Button (exact match to sgpa-cal) */}
      <button
        className="vce-feedback-btn"
        onClick={() =>
          window.open(
            "https://github.com/harshith397/qp/issues",
            "_blank",
            "noopener,noreferrer",
          )
        }
        title="Send Feedback"
        aria-label="Send Feedback"
      >
        <svg
          xmlns="http://www.w3.org/2000/svg"
          width="16"
          height="16"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          style={{ transition: "stroke 0.2s ease" }}
        >
          <path d="M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z" />
        </svg>
        <span>Feedback</span>
      </button>

      {/* Header (exact match to sgpa-cal) */}
      <header className="vce-header">
        <img src={collegeLogo} alt="College Logo" className="vce-header-logo" />
        <div style={{ display: "flex", flexDirection: "column" }}>
          <h1 className="vce-header-title">Question Papers</h1>
          <span className="vce-header-subtitle">
            Vasavi College of Engineering
            {data?.generated_at ? ` · ${formatUpdated(data.generated_at)}` : ""}
          </span>
        </div>
      </header>

      {/* Cascading Selection Card (exact match to sgpa-cal) */}
      <div className="vce-card">
        {view === "indexed" && (
          <>
            <div style={{ marginBottom: "16px" }}>
              <label htmlFor="program-select" className="vce-label">
                1. Program
              </label>
              <SmartSelect
                id="program-select"
                value={selectedProgram}
                onChange={handleProgramChange}
                placeholder="Select program..."
                options={[
                  { label: "All programs", value: "" },
                  ...availablePrograms.map((p) => ({ label: p, value: p })),
                ]}
              />
            </div>

            {selectedProgram && (
              <div
                style={{
                  marginBottom: "16px",
                  animation: "fadeIn 0.3s ease",
                }}
              >
                <label htmlFor="dept-select" className="vce-label">
                  2. Department
                </label>
                <SmartSelect
                  id="dept-select"
                  value={selectedDept}
                  onChange={handleDeptChange}
                  placeholder="All departments"
                  options={[
                    { label: "All departments", value: "" },
                    ...availableDepts.map((d) => ({ label: d, value: d })),
                  ]}
                />
              </div>
            )}

            {selectedDept && (
              <div
                style={{
                  marginBottom: "16px",
                  animation: "fadeIn 0.3s ease",
                }}
              >
                <label htmlFor="sem-select" className="vce-label">
                  3. Semester
                </label>
                <SmartSelect
                  id="sem-select"
                  value={selectedSem}
                  onChange={handleSemChange}
                  placeholder="All semesters"
                  options={[
                    { label: "All semesters", value: "" },
                    ...availableSems.map((s) => ({
                      label: `Semester ${s}`,
                      value: s,
                    })),
                  ]}
                />
              </div>
            )}

            {selectedSem && availableYears.length > 0 && (
              <div
                style={{
                  marginBottom: "16px",
                  animation: "fadeIn 0.3s ease",
                }}
              >
                <label htmlFor="year-select" className="vce-label">
                  4. Year
                </label>
                <SmartSelect
                  id="year-select"
                  value={selectedYear}
                  onChange={setSelectedYear}
                  placeholder="All years"
                  options={[
                    { label: "All years", value: "" },
                    ...availableYears.map((y) => ({ label: y, value: y })),
                  ]}
                />
              </div>
            )}
          </>
        )}

        <div>
          <label htmlFor="paper-search" className="vce-label">
            Search
          </label>
          <input
            id="paper-search"
            type="search"
            className="vce-search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search file path, subject, or year..."
          />
        </div>
      </div>

      {/* Results meta & optional Unidentified toggle */}
      <div className="vce-list-meta">
        <span>
          {error
            ? error
            : !data
              ? "Loading index..."
              : `${visibleRows.length} ${visibleRows.length === 1 ? "file" : "files"}`}
        </span>

        {unidentified.length > 0 && (
          <div className="vce-tab-toggle" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={view === "indexed"}
              className={`vce-tab-btn ${view === "indexed" ? "active" : ""}`}
              onClick={() => setView("indexed")}
            >
              Indexed ({stats.published_entries ?? 0})
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={view === "unidentified"}
              className={`vce-tab-btn ${view === "unidentified" ? "active" : ""}`}
              onClick={() => setView("unidentified")}
            >
              Unidentified ({unidentified.length})
            </button>
          </div>
        )}
      </div>

      {/* Plain clickable list of file paths (no card-per-paper) */}
      {error ? (
        <div className="vce-card vce-empty-state">{error}</div>
      ) : !data ? (
        <div className="vce-card vce-empty-state">
          Loading question paper index...
        </div>
      ) : visibleRows.length === 0 ? (
        <div className="vce-card vce-empty-state">
          {(stats.published_entries ?? 0) === 0 && view === "indexed"
            ? "No papers published yet."
            : "No matching PDF links found."}
        </div>
      ) : (
        <ul className="vce-paper-list" style={{ animation: "fadeIn 0.3s ease" }}>
          {visibleRows.map((row) => {
            const { folder, filename } = splitPathAndName(row);
            return (
              <li key={row.key || row.url} className="vce-paper-item">
                <a
                  href={row.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="vce-paper-link"
                >
                  {folder && <span className="vce-paper-folder">{folder}</span>}
                  <span className="vce-paper-name">{filename}</span>
                </a>
              </li>
            );
          })}
        </ul>
      )}

      {(stats.needs_vision > 0 || stats.vision_in_progress > 0) && (
        <p className="vce-instruction-note">
          {(stats.needs_vision || 0) + (stats.vision_in_progress || 0)} bundled /
          unclear PDF(s) queued for vision scanning.
        </p>
      )}
    </div>
  );
}
