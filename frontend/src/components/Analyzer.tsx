import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { api, ApiError } from '../api'
import type { AnalysisResponse } from '../types'
import { Reveal } from './Navbar'

interface CityError {
  message: string
  cityId: number
  supportedCount: number
  supportedRange: [number, number]
}

export function Analyzer() {
  const [bed, setBed] = useState('3')
  const [bath, setBath] = useState('2')
  const [city, setCity] = useState('42')
  const [image, setImage] = useState<File | null>(null)
  const [dragging, setDragging] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [cityError, setCityError] = useState<CityError | null>(null)
  const [result, setResult] = useState<AnalysisResponse | null>(null)

  const submit = async (event: React.FormEvent) => {
    event.preventDefault()
    setLoading(true)
    setError('')
    setCityError(null)
    setResult(null)
    try {
      setResult(await api.analyze(Number(bed), Number(bath), Number(city), image || undefined))
    } catch (err) {
      if (err instanceof ApiError && err.code === 'unsupported_city') {
        setCityError({
          message: err.message,
          cityId: Number(err.fields.city_id),
          supportedCount: Number(err.fields.supported_count),
          supportedRange: err.fields.supported_range as [number, number],
        })
      } else {
        setError(err instanceof Error ? err.message : 'Analysis failed')
      }
    } finally {
      setLoading(false)
    }
  }

  const onDrop = (event: React.DragEvent) => {
    event.preventDefault()
    setDragging(false)
    const file = event.dataTransfer.files?.[0]
    if (file) setImage(file)
  }

  return (
    <section className="section section-alt" id="analyze">
      <div className="container">
        <Reveal>
          <div className="section-head">
            <h2>Run an analysis</h2>
            <p>
              Enter structural details. The model uses only bed, bath and city —
              matching the validated experiment contract. An image is optional and
              is only scored when a visual checkpoint is actually available.
            </p>
          </div>
        </Reveal>

        <div className="analyzer-grid">
          <Reveal>
            <form className="card" onSubmit={submit}>
              <h3 className="card-title">Property details</h3>
              <p className="card-sub">Real inference from the shipped tabular checkpoint.</p>

              <div className="field-row">
                <div className="field">
                  <label htmlFor="bed">Bedrooms</label>
                  <input id="bed" type="number" min="0.5" max="20" step="0.5" value={bed}
                         onChange={(e) => setBed(e.target.value)} required />
                </div>
                <div className="field">
                  <label htmlFor="bath">Bathrooms</label>
                  <input id="bath" type="number" min="0.5" max="20" step="0.1" value={bath}
                         onChange={(e) => setBath(e.target.value)} required />
                </div>
              </div>

              <div className="field">
                <label htmlFor="city">City ID</label>
                <input id="city" type="number" min="0" step="1" value={city}
                       onChange={(e) => setCity(e.target.value)} required />
                <small className="field-hint">Only city IDs learned during training are accepted; unknown IDs are rejected, not guessed.</small>
              </div>

              <div className="field">
                <label>Exterior photo (optional)</label>
                <div
                  className={`dropzone ${dragging ? 'dragging' : ''}`}
                  onClick={() => document.getElementById('image-input')?.click()}
                  onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={onDrop}
                  role="button"
                  tabIndex={0}
                >
                  <div className="dropzone-icon">⬆</div>
                  <p>{image ? <span className="filename">{image.name}</span> : 'Drop an image here or click to browse'}</p>
                </div>
                <input id="image-input" type="file" accept="image/jpeg,image/png,image/webp"
                       hidden onChange={(e) => setImage(e.target.files?.[0] || null)} />
              </div>

              <button className="btn btn-primary" type="submit" disabled={loading}>
                {loading ? <><span className="spinner" /> Analysing…</> : 'Analyze property'}
              </button>
              {error && <p className="result-note">{error}</p>}
            </form>
          </Reveal>

          <div className="card" id="results">
            <h3 className="card-title">Analysis result</h3>
            <p className="card-sub">Transparent provenance for every output.</p>
            <AnimatePresence mode="wait">
              {!result && !loading && (
                <motion.div className="result-empty" key="empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                  <div className="icon">◎</div>
                  <p>Submit the form to see a result.</p>
                </motion.div>
              )}
              {loading && (
                <motion.div className="result-empty" key="loading" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                  <div className="spinner" style={{ margin: '0 auto 14px', borderColor: 'rgba(110,231,183,0.25)', borderTopColor: 'var(--accent)' }} />
                  <p>Running the model…</p>
                </motion.div>
              )}
              {cityError && !loading && (
                <motion.div className="city-error" key="city-error" role="alert"
                            initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                  <span className="city-error-badge">▲ Unsupported city</span>
                  <h4>City {cityError.cityId} cannot be analysed</h4>
                  <p>{cityError.message}</p>
                  <div className="city-error-meta">
                    <span>Submitted: <strong>{cityError.cityId}</strong></span>
                    <span>Known IDs: <strong>{cityError.supportedCount}</strong></span>
                    <span>Range: <strong>{cityError.supportedRange[0]}–{cityError.supportedRange[1]}</strong> (with gaps)</span>
                  </div>
                  <p className="city-error-action">Enter a known city ID and run the analysis again. No prediction was produced.</p>
                </motion.div>
              )}
              {result && (
                <motion.div key="result" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                  <span className={`result-badge ${result.structural.model_available ? 'live' : 'partial'}`}>
                    {result.structural.model_available ? '● Live model' : '▲ Model unavailable'}
                  </span>
                  <motion.h4
                    className="result-verdict"
                    initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }}
                  >
                    {result.structural.label}
                  </motion.h4>
                  <p className="result-confidence">
                    {result.structural.model_available
                      ? `Confidence ${(result.structural.confidence * 100).toFixed(1)}% · ${result.structural.provenance}`
                      : 'No prediction was produced.'}
                  </p>

                  {result.structural.model_available && Object.entries(result.structural.probabilities).map(([label, value]) => (
                    <motion.div className="prob-row" key={label} initial={{ opacity: 0, x: -10 }} animate={{ opacity: 1, x: 0 }}>
                      <span className="prob-label">{label}</span>
                      <div className="prob-track">
                        <motion.div className={`prob-fill ${label}`} initial={{ width: 0 }}
                                    animate={{ width: `${value * 100}%` }} transition={{ duration: 0.7 }} />
                      </div>
                      <span className="prob-value">{(value * 100).toFixed(0)}%</span>
                    </motion.div>
                  ))}

                  <div className="result-note info">
                    <strong>Image:</strong> {result.image.detail}
                  </div>
                  <div className="result-note">
                    <strong>Price:</strong> {result.price.detail}
                  </div>
                  {result.warnings.length > 0 && (
                    <ul className="warning-list">{result.warnings.map((w, i) => <li key={i}>{w}</li>)}</ul>
                  )}
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>
      </div>
    </section>
  )
}
