import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowUpRight,
  Bot,
  Check,
  CheckCircle2,
  Code2,
  Copy,
  Database,
  FileCode2,
  FolderGit2,
  GitBranch,
  Layers,
  Loader2,
  Menu,
  MessageSquarePlus,
  Plus,
  RefreshCw,
  Send,
  Sparkles,
  Trash2,
  User,
  X,
} from "lucide-react";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000/api";

const STARTER_PROMPTS = [
  "What does this project do, in simple terms?",
  "Where does the app start, and how do the main parts connect?",
  "What happens when a user hits an error?",
  "Which files should I look at first to understand this project?",
];

function formatSectionType(type) {
  const labels = {
    function: "Functions",
    method: "Methods",
    class: "Classes",
    class_header: "Class headers",
    struct: "Data structures",
    interface: "Interfaces",
    enum: "Enums",
    module_top_level: "Top-level code",
    fallback_block: "Other files",
    type: "Types",
    module: "Modules",
  };
  return labels[type] || type.replaceAll("_", " ");
}

function normalizeProject(entry) {
  if (typeof entry === "string") {
    return { namespace: entry, repo_url: "" };
  }
  return { namespace: entry.namespace || "", repo_url: entry.repo_url || "" };
}

function formatTimestamp(ts) {
  if (!ts) return "—";
  const parsed = new Date(ts.includes("T") ? ts : `${ts.replace(" ", "T")}Z`);
  if (Number.isNaN(parsed.getTime())) return ts;
  return parsed.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export default function App() {
  // Connectivity & layout
  const [backendStatus, setBackendStatus] = useState("checking"); // checking | online | offline
  const [sidebarOpen, setSidebarOpen] = useState(false);

  // Ingest state
  const [repoUrl, setRepoUrl] = useState("");
  const [forceFull, setForceFull] = useState(false);
  const [isIngesting, setIsIngesting] = useState(false);
  const [ingestStatus, setIngestStatus] = useState({ type: "", message: "" });
  const [lastSyncStats, setLastSyncStats] = useState(null);

  // Project state
  const [projects, setProjects] = useState([]);
  const [selectedProject, setSelectedProject] = useState("");
  const [isLoadingProjects, setIsLoadingProjects] = useState(false);
  const [isReindexing, setIsReindexing] = useState(false);
  const [projectStats, setProjectStats] = useState(null);
  const [isLoadingStats, setIsLoadingStats] = useState(false);

  // Chat state
  const [chatHistory, setChatHistory] = useState([]);
  const [currentMessage, setCurrentMessage] = useState("");
  const [isQuerying, setIsQuerying] = useState(false);
  const [queryError, setQueryError] = useState("");
  const [copiedIdx, setCopiedIdx] = useState(null);

  const messagesEndRef = useRef(null);
  const inputRef = useRef(null);

  const fetchProjects = useCallback(async () => {
    setIsLoadingProjects(true);
    try {
      const res = await fetch(`${API_URL}/projects`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const normalized = (data.projects || []).map(normalizeProject).filter((p) => p.namespace);
      setProjects(normalized);
      setBackendStatus("online");
      setSelectedProject((prev) => {
        if (prev && normalized.some((p) => p.namespace === prev)) return prev;
        return normalized.length > 0 ? normalized[0].namespace : "";
      });
    } catch {
      setBackendStatus("offline");
    } finally {
      setIsLoadingProjects(false);
    }
  }, []);

  const fetchProjectStats = useCallback(async (namespace) => {
    if (!namespace) {
      setProjectStats(null);
      return;
    }
    setIsLoadingStats(true);
    try {
      const res = await fetch(`${API_URL}/projects/${encodeURIComponent(namespace)}/stats`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setProjectStats(data);
    } catch {
      setProjectStats(null);
    } finally {
      setIsLoadingStats(false);
    }
  }, []);

  useEffect(() => {
    fetchProjects();
  }, [fetchProjects]);

  useEffect(() => {
    fetchProjectStats(selectedProject);
  }, [selectedProject, fetchProjectStats]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [chatHistory, isQuerying]);

  const currentProjectObj = projects.find((p) => p.namespace === selectedProject);

  const handleIngest = async (e) => {
    e.preventDefault();
    const trimmed = repoUrl.trim();
    if (!trimmed) return;

    setIsIngesting(true);
    setIngestStatus({
      type: "info",
      message: forceFull
        ? "Downloading project and reading all files from scratch..."
        : "Downloading project and saving only what's new...",
    });
    setLastSyncStats(null);

    try {
      const res = await fetch(`${API_URL}/ingest`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ repo_url: trimmed, force_full: forceFull }),
      });
      const data = await res.json();

      if (res.ok && (data.success || data.namespace)) {
        const ns = data.namespace || "Repository";
        setIngestStatus({
          type: "success",
          message: `"${ns}" is ready to ask questions about.`,
        });
        if (data.sync_stats) {
          setLastSyncStats(data.sync_stats);
        }
        setRepoUrl("");
        await fetchProjects();
        if (data.namespace) {
          setSelectedProject(data.namespace);
          await fetchProjectStats(data.namespace);
        }
      } else {
        setIngestStatus({ type: "error", message: data.detail || "Could not add this project." });
      }
    } catch (error) {
      setIngestStatus({ type: "error", message: `Could not reach the server: ${error.message}` });
      setBackendStatus("offline");
    } finally {
      setIsIngesting(false);
    }
  };

  const handleReindex = async () => {
    const targetUrl = currentProjectObj?.repo_url || repoUrl.trim();
    if (!targetUrl) {
      setIngestStatus({
        type: "error",
        message: "Paste the project's GitHub link above so we can check for updates.",
      });
      return;
    }

    setIsReindexing(true);
    setIngestStatus({
      type: "info",
      message: `Checking "${selectedProject || targetUrl}" for changes...`,
    });
    try {
      const res = await fetch(`${API_URL}/reindex`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ repo_url: targetUrl, force_full: forceFull }),
      });
      const data = await res.json();

      if (res.ok) {
        setIngestStatus({
          type: "success",
          message: `"${data.namespace}" is up to date.`,
        });
        if (data.sync_stats) {
          setLastSyncStats(data.sync_stats);
        }
        await fetchProjectStats(data.namespace || selectedProject);
      } else {
        setIngestStatus({ type: "error", message: data.detail || "Could not update this project." });
      }
    } catch (error) {
      setIngestStatus({ type: "error", message: `Could not reach the server: ${error.message}` });
    } finally {
      setIsReindexing(false);
    }
  };

  const handleDeleteProject = async () => {
    if (!selectedProject) return;
    if (!window.confirm(`Remove "${selectedProject}" and all of its saved data?`)) return;

    try {
      const res = await fetch(`${API_URL}/projects/${encodeURIComponent(selectedProject)}`, {
        method: "DELETE",
      });
      if (res.ok) {
        setChatHistory([]);
        setProjectStats(null);
        setLastSyncStats(null);
        setIngestStatus({ type: "success", message: `Removed "${selectedProject}".` });
        setSelectedProject("");
        await fetchProjects();
      } else {
        const data = await res.json();
        setIngestStatus({ type: "error", message: data.detail || "Delete failed." });
      }
    } catch (error) {
      setIngestStatus({ type: "error", message: `Server error: ${error.message}` });
    }
  };

  const submitPrompt = async (promptText) => {
    const trimmed = promptText.trim();
    if (!selectedProject || !trimmed || isQuerying) return;

    const priorHistory = chatHistory.map(({ role, content }) => ({ role, content }));
    setChatHistory((prev) => [...prev, { role: "user", content: trimmed }]);
    setCurrentMessage("");
    setQueryError("");
    setIsQuerying(true);

    try {
      const res = await fetch(`${API_URL}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          namespace: selectedProject,
          prompt: trimmed,
          history: priorHistory,
        }),
      });
      const data = await res.json();

      if (res.ok) {
        setChatHistory((prev) => [
          ...prev,
          {
            role: "assistant",
            content: data.answer || "",
            sources: data.sources || [],
          },
        ]);
      } else {
        setQueryError(data.detail || "Sorry, something went wrong while answering your question.");
      }
    } catch (error) {
      setQueryError(`Could not reach the server: ${error.message}`);
      setBackendStatus("offline");
    } finally {
      setIsQuerying(false);
    }
  };

  const handleQuerySubmit = (e) => {
    e.preventDefault();
    submitPrompt(currentMessage);
  };

  const handleCopy = async (text, idx) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedIdx(idx);
      setTimeout(() => setCopiedIdx((cur) => (cur === idx ? null : cur)), 1500);
    } catch {
      // Clipboard API may be unavailable in restricted contexts
    }
  };

  const symbolEntries = Object.entries(projectStats?.symbol_types || {}).slice(0, 5);
  const maxSymbolCount = symbolEntries.reduce((max, [, count]) => Math.max(max, count), 1);

  return (
    <div className="app-shell">
      {/* Top Bar */}
      <header className="topbar">
        <div className="topbar-left">
          <button
            className="icon-btn mobile-toggle"
            onClick={() => setSidebarOpen((open) => !open)}
            aria-label="Toggle sidebar"
          >
            {sidebarOpen ? <X size={16} /> : <Menu size={16} />}
          </button>

          <div className="brand-mark">
            <Code2 size={18} strokeWidth={2.2} />
          </div>
          <div className="brand-text">
            <span className="brand-title">Code Navigator</span>
            <span className="brand-subtitle">Ask questions about any GitHub project</span>
          </div>
        </div>

        <div className="topbar-right">
          <span className="feature-chip">
            <GitBranch size={12} />
            Fast Smart Updates
          </span>

          <div
            className={`status-pill ${
              backendStatus === "online" ? "online" : backendStatus === "offline" ? "offline" : ""
            }`}
            title={`Server: ${API_URL}`}
          >
            <span className="status-dot" />
            <span>
              {backendStatus === "online"
                ? "Connected"
                : backendStatus === "offline"
                  ? "Disconnected"
                  : "Connecting..."}
            </span>
          </div>
        </div>
      </header>

      <div className="workspace">
        {/* Left Sidebar */}
        <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
          {/* Add Project Card */}
          <section className="panel-card">
            <div className="panel-header">
              <div className="panel-title">
                <span className="panel-icon">
                  <Plus size={13} />
                </span>
                Add a Project
              </div>
            </div>

            <form onSubmit={handleIngest} style={{ display: "flex", flexDirection: "column", gap: 9 }}>
              <input
                type="url"
                className="text-input"
                placeholder="Paste a GitHub link (https://github.com/...)"
                value={repoUrl}
                onChange={(e) => setRepoUrl(e.target.value)}
                aria-label="GitHub project link"
              />

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={forceFull}
                  onChange={(e) => setForceFull(e.target.checked)}
                />
                <span>Re-read everything from scratch</span>
              </label>

              <button type="submit" className="btn btn-primary" disabled={isIngesting || !repoUrl.trim()}>
                {isIngesting ? (
                  <>
                    <Loader2 size={14} className="spin" />
                    Adding project...
                  </>
                ) : (
                  <>
                    <Sparkles size={14} />
                    Add Project
                  </>
                )}
              </button>
            </form>

            {ingestStatus.message && (
              <div className={`banner ${ingestStatus.type}`}>
                {ingestStatus.type === "success" ? (
                  <CheckCircle2 size={14} style={{ flexShrink: 0, marginTop: 1 }} />
                ) : ingestStatus.type === "error" ? (
                  <AlertCircle size={14} style={{ flexShrink: 0, marginTop: 1 }} />
                ) : (
                  <Loader2 size={14} className="spin" style={{ flexShrink: 0, marginTop: 1 }} />
                )}
                <span>{ingestStatus.message}</span>
              </div>
            )}

            {lastSyncStats && (
              <div className="sync-report">
                <div className="sync-report-title">
                  <span>Latest update ({lastSyncStats.mode === "full" ? "Full read" : "Smart update"})</span>
                  <span style={{ fontFamily: "var(--font-mono)", fontSize: 10.5 }}>
                    {(lastSyncStats.elapsed_ms / 1000).toFixed(1)}s
                  </span>
                </div>
                <div className="sync-pills">
                  <span className="sync-pill">
                    <strong>{lastSyncStats.files_added}</strong> new
                  </span>
                  <span className="sync-pill">
                    <strong>{lastSyncStats.files_modified}</strong> changed
                  </span>
                  <span className="sync-pill">
                    <strong>{lastSyncStats.files_unchanged}</strong> unchanged
                  </span>
                  <span className="sync-pill">
                    <strong>{lastSyncStats.chunks_reused}</strong> reused
                  </span>
                </div>
              </div>
            )}
          </section>

          {/* Projects Card */}
          <section className="panel-card">
            <div className="panel-header">
              <div className="panel-title">
                <span className="panel-icon cyan">
                  <FolderGit2 size={13} />
                </span>
                Your Projects ({projects.length})
              </div>

              <button
                className="icon-btn"
                onClick={fetchProjects}
                disabled={isLoadingProjects}
                title="Refresh list"
                aria-label="Refresh project list"
              >
                <RefreshCw size={13} className={isLoadingProjects ? "spin" : ""} />
              </button>
            </div>

            {projects.length === 0 ? (
              <div className="empty-hint">
                {backendStatus === "offline"
                  ? "The server is not running right now. Start it to view your projects."
                  : "No projects added yet. Paste a GitHub link above to get started."}
              </div>
            ) : (
              <div className="project-list">
                {projects.map((proj) => {
                  const active = proj.namespace === selectedProject;
                  return (
                    <button
                      key={proj.namespace}
                      className={`project-item ${active ? "active" : ""}`}
                      onClick={() => {
                        setSelectedProject(proj.namespace);
                        setChatHistory([]);
                        setQueryError("");
                        setSidebarOpen(false);
                      }}
                    >
                      <span className="project-name">
                        <FileCode2 size={13} />
                        <span>{proj.namespace}</span>
                      </span>
                      {active && (
                        <span
                          style={{
                            width: 6,
                            height: 6,
                            borderRadius: "999px",
                            background: "var(--accent)",
                            flexShrink: 0,
                          }}
                        />
                      )}
                    </button>
                  );
                })}
              </div>
            )}

            {selectedProject && (
              <div className="project-actions">
                <button
                  className="btn btn-ghost"
                  style={{ flex: 1 }}
                  onClick={handleReindex}
                  disabled={isReindexing}
                  title="Update only what changed since last time"
                >
                  <RefreshCw size={12} className={isReindexing ? "spin" : ""} />
                  {isReindexing ? "Updating..." : "Check for Updates"}
                </button>

                <button
                  className="icon-btn danger"
                  onClick={handleDeleteProject}
                  title={`Remove ${selectedProject}`}
                  aria-label={`Remove ${selectedProject}`}
                >
                  <Trash2 size={13} />
                </button>
              </div>
            )}
          </section>

          {/* Project Overview Card */}
          <section className="panel-card">
            <div className="panel-header">
              <div className="panel-title">
                <span className="panel-icon emerald">
                  <Database size={13} />
                </span>
                What's Inside
              </div>
              {isLoadingStats && <Loader2 size={12} className="spin" style={{ color: "var(--text-muted)" }} />}
            </div>

            {!selectedProject || !projectStats ? (
              <div className="empty-hint">Pick a project to see how many files and code sections are saved.</div>
            ) : (
              <>
                <div className="stat-grid">
                  <div className="stat-tile">
                    <div className="stat-value">{projectStats.indexed_files}</div>
                    <div className="stat-label">Files Saved</div>
                  </div>
                  <div className="stat-tile">
                    <div className="stat-value">{projectStats.indexed_chunks}</div>
                    <div className="stat-label">Code Sections</div>
                  </div>
                </div>

                {symbolEntries.length > 0 && (
                  <div className="symbol-bars">
                    {symbolEntries.map(([symType, count]) => (
                      <div key={symType} className="symbol-row">
                        <div className="symbol-meta">
                          <span>{formatSectionType(symType)}</span>
                          <span>{count}</span>
                        </div>
                        <div className="symbol-track">
                          <div
                            className="symbol-fill"
                            style={{ width: `${Math.max(8, (count / maxSymbolCount) * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                  Last updated: {formatTimestamp(projectStats.last_indexed)}
                </div>
              </>
            )}
          </section>
        </aside>

        {/* Main Chat Workspace */}
        <main className="chat-pane">
          <div className="chat-header">
            <div className="chat-context">
              <Layers size={14} style={{ color: "var(--text-muted)" }} />
              <span className="chat-context-label">Current project:</span>
              <span className="chat-context-badge">
                {selectedProject || "None selected"}
              </span>
            </div>

            <button
              className="btn btn-ghost"
              onClick={() => {
                setChatHistory([]);
                setQueryError("");
                inputRef.current?.focus();
              }}
              disabled={chatHistory.length === 0}
            >
              <MessageSquarePlus size={13} />
              New Chat
            </button>
          </div>

          <div className="chat-stream">
            <div className="chat-stream-inner">
              {chatHistory.length === 0 ? (
                <div className="welcome-state">
                  <div className="welcome-icon">
                    <Sparkles size={24} />
                  </div>
                  <h1 className="welcome-title">
                    {selectedProject ? `Ask about ${selectedProject}` : "Add a GitHub project to begin"}
                  </h1>
                  <p className="welcome-subtitle">
                    Ask any question in plain English. We read the right functions and files and
                    show you exactly where each answer came from.
                  </p>

                  {selectedProject && (
                    <div className="prompt-grid">
                      {STARTER_PROMPTS.map((prompt) => (
                        <button
                          key={prompt}
                          className="prompt-card"
                          onClick={() => submitPrompt(prompt)}
                          disabled={isQuerying}
                        >
                          <span>{prompt}</span>
                          <ArrowUpRight size={14} style={{ flexShrink: 0, color: "var(--accent)" }} />
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              ) : (
                chatHistory.map((msg, idx) => (
                  <div key={idx} className={`msg-row ${msg.role}`}>
                    {msg.role === "assistant" && (
                      <div className="msg-avatar assistant">
                        <Bot size={15} />
                      </div>
                    )}

                    <div className={`msg-bubble ${msg.role}`}>
                      <div>{msg.content}</div>

                      {msg.role === "assistant" && (
                        <div className="msg-footer">
                          <div className="sources-header">
                            <span className="sources-label">
                              <FileCode2 size={11} />
                              {msg.sources?.length ? `Files used (${msg.sources.length})` : "Answer"}
                            </span>
                            <button className="copy-btn" onClick={() => handleCopy(msg.content, idx)}>
                              {copiedIdx === idx ? <Check size={11} /> : <Copy size={11} />}
                              {copiedIdx === idx ? "Copied" : "Copy"}
                            </button>
                          </div>

                          {msg.sources && msg.sources.length > 0 && (
                            <div className="sources-list">
                              {msg.sources.map((src, i) => (
                                <span key={i} className="source-chip">
                                  {src}
                                </span>
                              ))}
                            </div>
                          )}
                        </div>
                      )}
                    </div>

                    {msg.role === "user" && (
                      <div className="msg-avatar user">
                        <User size={15} />
                      </div>
                    )}
                  </div>
                ))
              )}

              {isQuerying && (
                <div className="msg-row assistant">
                  <div className="msg-avatar assistant">
                    <Bot size={15} />
                  </div>
                  <div className="msg-bubble assistant">
                    <div className="typing-dots" aria-label="Generating answer">
                      <span />
                      <span />
                      <span />
                    </div>
                  </div>
                </div>
              )}

              {queryError && (
                <div className="banner error">
                  <AlertCircle size={14} style={{ flexShrink: 0, marginTop: 1 }} />
                  <span>{queryError}</span>
                </div>
              )}

              <div ref={messagesEndRef} />
            </div>
          </div>

          <form className="composer-wrap" onSubmit={handleQuerySubmit}>
            <div className="composer-box">
              <textarea
                ref={inputRef}
                rows="2"
                className="composer-input"
                value={currentMessage}
                onChange={(e) => setCurrentMessage(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    submitPrompt(currentMessage);
                  }
                }}
                placeholder={
                  selectedProject
                    ? `Ask a question about ${selectedProject} in plain English...`
                    : "Add or select a project on the left to start asking questions..."
                }
                disabled={!selectedProject || isQuerying}
              />
              <div className="composer-bar">
                <div className="composer-hint">
                  <span className="kbd">Enter</span> to ask · <span className="kbd">Shift + Enter</span> for a new line
                </div>

                <button
                  type="submit"
                  className="btn btn-send"
                  disabled={isQuerying || !currentMessage.trim() || !selectedProject}
                >
                  {isQuerying ? <Loader2 size={14} className="spin" /> : <Send size={14} />}
                  Ask
                </button>
              </div>
            </div>
          </form>
        </main>
      </div>
    </div>
  );
}
