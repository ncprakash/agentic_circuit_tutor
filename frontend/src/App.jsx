
import { useMemo, useState } from 'react'
import {
  Upload, Image as ImageIcon, Zap, ScanSearch, GitBranch, ShieldCheck,
  BookOpen, LoaderCircle, AlertTriangle, CheckCircle2, XCircle, Download,
  RefreshCw, ChevronDown, ChevronUp
} from 'lucide-react'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

function Section({ icon: Icon, title, children, right }) {
  return (
    <section className="panel">
      <div className="section-head">
        <div className="section-title"><Icon size={18} /><h2>{title}</h2></div>
        {right}
      </div>
      {children}
    </section>
  )
}

function JsonBlock({ value }) {
  return <pre className="json">{JSON.stringify(value, null, 2)}</pre>
}

function App() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [expanded, setExpanded] = useState({})

  const zooms = result?.zooms || []
  const status = result?.status || ''
  const statusClass = status.includes('verified') ? 'good' : 'caution'

  const fileSize = useMemo(() => {
    if (!file) return ''
    return `${(file.size / 1024 / 1024).toFixed(2)} MB`
  }, [file])

  function chooseFile(nextFile) {
    setResult(null)
    setError('')
    setFile(nextFile || null)
    setPreview(nextFile ? URL.createObjectURL(nextFile) : '')
  }

  async function analyze() {
    if (!file) return
    setLoading(true)
    setError('')
    setResult(null)
    try {
      const body = new FormData()
      body.append('file', file)
      const response = await fetch(`${API_URL}/analyze`, { method: 'POST', body })
      const payload = await response.json()
      if (!response.ok) throw new Error(payload.detail || 'Analysis failed')
      setResult(payload)
    } catch (err) {
      setError(err.message || 'Could not connect to the backend.')
    } finally {
      setLoading(false)
    }
  }

  function downloadResult() {
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'circuit-analysis.json'
    a.click()
    URL.revokeObjectURL(url)
  }

  function toggle(key) {
    setExpanded(prev => ({ ...prev, [key]: !prev[key] }))
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand-mark"><Zap size={21} fill="currentColor" /></div>
        <div>
          <div className="brand-name">Circuit<span>Lens</span></div>
          <div className="brand-subtitle">Agentic circuit understanding & physics tutor</div>
        </div>
        <div className="topbar-tag">RESEARCH PROTOTYPE</div>
      </header>

      <div className="hero">
        <div className="eyebrow">VISION · REASONING · LEARNING</div>
        <h1>Understand circuits,<br /><span>not just their symbols.</span></h1>
        <p>Upload a circuit diagram. The agent inspects uncertain regions, reconstructs its connections and verifies basic physics before explaining the result.</p>
      </div>

      <div className="workspace">
        <div className="left-column">
          <Section icon={Upload} title="Circuit image">
            <label className={`upload-zone ${file ? 'has-file' : ''}`}>
              <input
                type="file"
                accept="image/png,image/jpeg,image/webp"
                onChange={e => chooseFile(e.target.files?.[0])}
              />
              {preview ? (
                <>
                  <img className="preview-image" src={preview} alt="Uploaded circuit diagram" />
                  <div className="file-meta"><ImageIcon size={15} /> {file.name} <span>{fileSize}</span></div>
                </>
              ) : (
                <>
                  <div className="upload-icon"><Upload size={25} /></div>
                  <strong>Drop your circuit image here</strong>
                  <span>or click to browse · PNG, JPG, WEBP · max 12 MB</span>
                </>
              )}
            </label>
            <div className="button-row">
              <button className="primary-button" disabled={!file || loading} onClick={analyze}>
                {loading ? <><LoaderCircle className="spin" size={17} /> Analyzing circuit...</> : <><ScanSearch size={17} /> Analyze circuit</>}
              </button>
              {file && <button className="quiet-button" onClick={() => chooseFile(null)} disabled={loading}>Clear</button>}
            </div>
            {error && <div className="error-box"><AlertTriangle size={17} />{error}</div>}
            {loading && <div className="progress-note">The backend is inspecting the full image, selecting zoom regions, extracting a graph and checking connectivity. This can take a minute.</div>}
          </Section>

          <Section icon={GitBranch} title="Analysis pipeline">
            <div className="pipeline">
              {[
                ['01', 'Agentic zoom', 'Find ambiguous details and reinspect crops', ScanSearch],
                ['02', 'Circuit recognition', 'Identify components, terminals and nodes', GitBranch],
                ['03', 'Physics verification', 'Check paths and switch states', ShieldCheck],
                ['04', 'LLM explanation', 'Explain verified facts in student-friendly language', BookOpen]
              ].map(([num, title, desc, Icon], i) => (
                <div className="pipeline-step" key={num}>
                  <div className={`pipeline-number ${result ? 'complete' : ''}`}>{result ? <CheckCircle2 size={16} /> : num}</div>
                  <div className="pipeline-icon"><Icon size={17} /></div>
                  <div className="pipeline-copy"><strong>{title}</strong><span>{desc}</span></div>
                  {i < 3 && <div className="pipeline-line" />}
                </div>
              ))}
            </div>
          </Section>
        </div>

        <div className="right-column">
          {!result ? (
            <div className="empty-state">
              <div className="empty-art"><GitBranch size={42} /><Zap size={20} /></div>
              <h2>Your circuit analysis will appear here</h2>
              <p>Start by uploading a clear textbook-style circuit. For the first test, use a battery, bulb and switch.</p>
              <div className="tip"><strong>Testing tip</strong><span>Try one open-switch and one closed-switch diagram to compare the verification results.</span></div>
            </div>
          ) : (
            <>
              <div className={`status-banner ${statusClass}`}>
                {statusClass === 'good' ? <CheckCircle2 size={19} /> : <AlertTriangle size={19} />}
                <div><strong>{status.replaceAll('_', ' ')}</strong><span>Verification outcome from the extracted circuit graph</span></div>
                <button className="icon-button" title="Download JSON" onClick={downloadResult}><Download size={17} /></button>
              </div>

              <Section icon={ScanSearch} title="Agentic zoom inspection" right={<span className="count-pill">{zooms.length} regions</span>}>
                <p className="muted">{result.inspection?.summary || 'No initial summary returned.'}</p>
                {zooms.length === 0 && <div className="small-note">No regions were selected for zoom. This may mean the model found no ambiguity, or it missed one.</div>}
                {zooms.map((item, i) => (
                  <div className="accordion" key={i}>
                    <button className="accordion-trigger" onClick={() => toggle(`zoom-${i}`)}>
                      <span>Region {item.region_number}: {item.region?.reason || 'Selected region'}</span>
                      {expanded[`zoom-${i}`] ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
                    </button>
                    {expanded[`zoom-${i}`] && <JsonBlock value={item} />}
                  </div>
                ))}
              </Section>

              <Section icon={GitBranch} title="Extracted circuit graph">
                <JsonBlock value={result.circuit_graph} />
              </Section>

              <Section icon={ShieldCheck} title="Physics verification">
                <p className="verification-conclusion">{result.verification?.conclusion}</p>
                <JsonBlock value={result.verification} />
              </Section>

              <Section icon={BookOpen} title="Explanation for the student">
                <div className="explanation">{result.explanation}</div>
              </Section>

              {result.warnings?.length > 0 && (
                <div className="warnings">
                  <strong><AlertTriangle size={16} /> Review these warnings</strong>
                  {result.warnings.map((w, i) => <p key={i}>{w}</p>)}
                </div>
              )}
            </>
          )}
        </div>
      </div>
      <footer> CircuitLens · Experimental educational AI · Verify results before relying on them </footer>
    </main>
  )
}

export default App
