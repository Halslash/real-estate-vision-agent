import { useEffect, useRef, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { api, ApiError } from '../api'
import type { AnalysisResponse, CityOption } from '../types'
import {
  categoryDescription,
  categoryTone,
  formatCurrency,
  formatFileSize,
  formatPercent,
  imageSourceLabel,
  titleLabel,
} from '../format'
import { Reveal } from './Navbar'

const CLASSES = ['low', 'average', 'high'] as const
const ACCEPTED_IMAGE_TYPES = ['image/jpeg', 'image/png', 'image/webp']

interface CityError {
  message: string
  cityId: number
  supportedCount: number
  supportedRange: [number, number]
}

function percentNumber(value?: number | null): number {
  if (value == null || !Number.isFinite(value)) return 0
  return Number((value * 100).toFixed(1))
}

export function Analyzer() {
  const [bed, setBed] = useState('3')
  const [bath, setBath] = useState('2')
  const [city, setCity] = useState('')
  const [cities, setCities] = useState<CityOption[]>([])
  const [cityLoading, setCityLoading] = useState(true)
  const [cityLoadError, setCityLoadError] = useState('')
  const [sqft, setSqft] = useState('1500')
  const [image, setImage] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [dragging, setDragging] = useState(false)
  const [uploadError, setUploadError] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [cityError, setCityError] = useState<CityError | null>(null)
  const [result, setResult] = useState<AnalysisResponse | null>(null)
  const formRef = useRef<HTMLFormElement>(null)
  const imageInputRef = useRef<HTMLInputElement>(null)

  useEffect(() => () => {
    if (preview) URL.revokeObjectURL(preview)
  }, [preview])

  useEffect(() => {
    let active = true
    api.formOptions()
      .then((options) => {
        if (!active) return
        setCities(options.cities)
        if (options.cities.length === 0) setCityLoadError('Supported cities are unavailable; analysis cannot run.')
      })
      .catch(() => {
        if (active) setCityLoadError('Supported cities could not be loaded; analysis cannot run.')
      })
      .finally(() => {
        if (active) setCityLoading(false)
      })
    return () => { active = false }
  }, [])

  const chooseImage = (file?: File) => {
    setUploadError('')
    if (!file) {
      setImage(null)
      setPreview(null)
      return
    }
    if (!ACCEPTED_IMAGE_TYPES.includes(file.type)) {
      if (imageInputRef.current) imageInputRef.current.value = ''
      setUploadError('Choose a JPG, PNG or WebP photo.')
      return
    }
    setImage(file)
    setPreview(URL.createObjectURL(file))
  }

  const onDrop = (event: React.DragEvent) => {
    event.preventDefault()
    setDragging(false)
    chooseImage(event.dataTransfer.files?.[0])
  }

  const submit = async (event: React.FormEvent) => {
    event.preventDefault()
    const bedValue = Number(bed)
    const bathValue = Number(bath)
    const hasSqft = sqft.trim() !== ''
    const sqftValue = hasSqft ? Number(sqft) : undefined
    const cityValue = Number(city)

    if (!city || !cities.some((option) => option.id === cityValue)) {
      setError('Choose a supported city before analysing.')
      return
    }
    if (![bedValue, bathValue].every(Number.isFinite)
      || bedValue <= 0 || bedValue > 20
      || bathValue < 0 || bathValue > 20
      || (hasSqft && (!Number.isFinite(sqftValue) || sqftValue! <= 0 || sqftValue! > 1_000_000))) {
      setError('Enter bedrooms above 0 and bathrooms 0–20; if provided, square footage must be 1–1,000,000.')
      return
    }

    setLoading(true)
    setError('')
    setCityError(null)
    setResult(null)
    try {
      setResult(await api.analyze(
        bedValue,
        bathValue,
        cityValue,
        image || undefined,
        sqftValue,
      ))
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

  const retry = () => formRef.current?.requestSubmit()

  return (
    <section className="section section-alt" id="analyze">
      <div className="container">
        <Reveal>
          <div className="section-head">
            <div>
              <h2>Analysis workspace</h2>
              <p>
                Submit a property to see live model output: structured condition classification,
                MobileNetV2 image scores and a separate regression estimate.
              </p>
            </div>
            <span className="section-scope">Live API output</span>
          </div>
        </Reveal>

        <div className="analyzer-grid">
          <form className="card form-card" ref={formRef} onSubmit={submit}>
            <div className="card-head">
              <h3>Property details</h3>
              <p>Only the fields the deployed models use: bedrooms, bathrooms, city and area.</p>
            </div>

            <div className="field-row">
              <div className="field">
                <label htmlFor="bed">Bedrooms</label>
                <input id="bed" type="number" min="0.5" max="20" step="0.5" value={bed}
                       placeholder="3" onChange={(e) => setBed(e.target.value)} required />
              </div>
              <div className="field">
                <label htmlFor="bath">Bathrooms</label>
                <input id="bath" type="number" min="0" max="20" step="0.1" value={bath}
                       placeholder="2" onChange={(e) => setBath(e.target.value)} required />
              </div>
            </div>

            <div className="field">
              <label htmlFor="city">City</label>
              <select id="city" value={city} required aria-describedby="city-hint"
                      disabled={cityLoading || Boolean(cityLoadError)}
                      onChange={(e) => setCity(e.target.value)}>
                <option value="">{cityLoading ? 'Loading supported cities…' : 'Choose a supported city'}</option>
                {cities.map((option) => (
                  <option key={option.id} value={option.id}>{option.name} · {option.id}</option>
                ))}
              </select>
              <small className="field-hint" id="city-hint">
                Only cities learned during training are offered. Unknown cities are rejected, not guessed.
              </small>
              {cityLoadError && <p className="field-error" role="alert">{cityLoadError}</p>}
            </div>

            <div className="field">
              <label htmlFor="sqft">Square footage <span className="optional">Optional</span></label>
              <input id="sqft" type="number" min="1" max="1000000" step="1" value={sqft}
                     placeholder="1500" aria-describedby="sqft-hint"
                     onChange={(e) => setSqft(e.target.value)} />
              <small className="field-hint" id="sqft-hint">
                Interior area is needed, with a photo, for the value estimate; condition reads beds, baths and city.
              </small>
            </div>

            <div className="field photo-field">
              <span className="field-label" id="photo-label">
                Exterior photo <span className="optional">Optional for condition</span>
              </span>
              <label
                className={`dropzone ${dragging ? 'dragging' : ''} ${preview ? 'has-photo' : ''}`}
                htmlFor="image-input"
                aria-describedby="photo-hint"
                onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
                onDragLeave={() => setDragging(false)}
                onDrop={onDrop}
              >
                <input
                  ref={imageInputRef}
                  id="image-input"
                  className="sr-only"
                  type="file"
                  accept="image/jpeg,image/png,image/webp"
                  aria-labelledby="photo-label"
                  onChange={(e) => chooseImage(e.target.files?.[0])}
                />
                {preview ? (
                  <span className="photo-selected">
                    <img src={preview} alt="Selected property photo" />
                    <span className="photo-copy">
                      <strong>{image?.name}</strong>
                      <span>{image ? formatFileSize(image.size) : ''} · Click to replace</span>
                    </span>
                  </span>
                ) : (
                  <span className="photo-prompt">
                    <strong>Drop a property photo here</strong>
                    <span>or click to browse</span>
                  </span>
                )}
              </label>
              <small className="field-hint" id="photo-hint">JPG, PNG or WebP. A photo enables image scoring; the value estimate also needs one.</small>
              {image && (
                <button className="text-action" type="button" onClick={() => {
                  chooseImage(undefined)
                  if (imageInputRef.current) imageInputRef.current.value = ''
                }}>
                  Remove photo
                </button>
              )}
              {uploadError && <p className="field-error" role="alert">{uploadError}</p>}
            </div>

            <button className="btn btn-primary" type="submit" disabled={loading || cityLoading || Boolean(cityLoadError)}>
              {loading ? <><span className="spinner" /> Analysing…</> : 'Analyze property'}
            </button>
          </form>

          <div className="card result-card" id="results" aria-live="polite">
            <div className="card-head result-head">
              <h3>Analysis result</h3>
              <p>Genuine API output with source detail kept one click away.</p>
            </div>

            <AnimatePresence mode="wait">
              {!result && !loading && !error && !cityError && (
                <motion.div className="result-state empty-state" key="empty"
                            initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                  <div className="empty-title">No analysis yet</div>
                  <p>Submit the form to see the condition category, confidence and value estimate.</p>
                  <div className="empty-preview" aria-hidden="true">
                    <div className="skeleton-line" />
                    <div className="skeleton-value" />
                    <div className="skeleton-bars"><span /><span /><span /></div>
                  </div>
                </motion.div>
              )}

              {loading && (
                <motion.div className="result-state" key="loading"
                            initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                  <p className="loading-title">Analysing property inputs…</p>
                  <div className="skeleton-line" />
                  <div className="skeleton-value" />
                  <div className="skeleton-bars"><span /><span /><span /></div>
                  <p className="loading-note">Loading the real checkpoint output. Nothing is sampled or invented.</p>
                </motion.div>
              )}

              {cityError && !loading && (
                <motion.div className="city-error" key="city-error" role="alert"
                            initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                  <h4>City {cityError.cityId} cannot be analysed</h4>
                  <p>{cityError.message}</p>
                  <div className="city-error-meta">
                    <span>Submitted <strong>{cityError.cityId}</strong></span>
                    <span>Known IDs <strong>{cityError.supportedCount}</strong></span>
                    <span>Range <strong className="num">{cityError.supportedRange[0]}–{cityError.supportedRange[1]}</strong> (with gaps)</span>
                  </div>
                  <p className="city-error-action">Choose a supported city and run the analysis again. No prediction was produced.</p>
                </motion.div>
              )}

              {error && !loading && (
                <motion.div className="error-state" key="error" role="alert"
                            initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                  <h4>Analysis couldn't finish</h4>
                  <p>{error}</p>
                  <button className="text-action" type="button" onClick={retry}>Try again</button>
                </motion.div>
              )}

              {result && !loading && (
                <motion.div key="result" className="result-content"
                            initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                  <div className="verdict-block">
                    <span className={`status-chip ${result.structural.model_available ? 'live' : 'partial'}`}>
                      {result.structural.model_available ? 'Live model' : 'Model unavailable'}
                    </span>
                    <motion.h4
                      className={`result-verdict ${categoryTone(result.structural.label)}`}
                      initial={{ opacity: 0, scale: 0.98 }} animate={{ opacity: 1, scale: 1 }}
                    >
                      {titleLabel(result.structural.label)}
                    </motion.h4>
                    <p className="result-confidence">
                      {result.structural.model_available
                        ? `Confidence ${formatPercent(result.structural.confidence)}`
                        : 'No structural prediction was produced.'}
                    </p>
                    <p className="result-description">{categoryDescription(result.structural.label)}</p>
                  </div>

                  {result.structural.model_available && (
                    <>
                      <div className="confidence-meter">
                        <div className="confidence-top">
                          <span>Confidence</span>
                          <strong className="num">{formatPercent(result.structural.confidence)}</strong>
                        </div>
                        <div
                          className="confidence-track"
                          role="meter"
                          aria-label="Structural model confidence"
                          aria-valuemin={0}
                          aria-valuemax={100}
                          aria-valuenow={percentNumber(result.structural.confidence)}
                        >
                          <motion.div className="confidence-fill" initial={{ width: 0 }}
                                      animate={{ width: `${percentNumber(result.structural.confidence)}%` }}
                                      transition={{ duration: 0.6, ease: 'easeOut' }} />
                        </div>
                      </div>

                      <div className="prob-list" role="group" aria-label="Condition probabilities">
                        {CLASSES.map((label) => {
                          const value = result.structural.probabilities[label]
                          return (
                            <motion.div className={`prob-row ${label}`} key={label}
                                        initial={{ opacity: 0, x: -6 }} animate={{ opacity: 1, x: 0 }}>
                              <span className="prob-label">{titleLabel(label)}</span>
                              <div className="prob-track" role="meter"
                                   aria-label={`${titleLabel(label)} probability`}
                                   aria-valuemin={0} aria-valuemax={100} aria-valuenow={percentNumber(value)}>
                                <motion.div className={`prob-fill ${label}`} initial={{ width: 0 }}
                                            animate={{ width: `${percentNumber(value)}%` }}
                                            transition={{ duration: 0.65, ease: 'easeOut' }} />
                              </div>
                              <span className="prob-value num">{formatPercent(value)}</span>
                            </motion.div>
                          )
                        })}
                      </div>

                      <details className="source-details">
                        <summary>Structural model source</summary>
                        <p>{result.structural.provenance}</p>
                      </details>
                    </>
                  )}

                  <div className="result-section image-section">
                    <div className="section-title-row">
                      <h5>Image analysis</h5>
                      {result.image.analysed && (
                        <span className="source-tag">
                          {imageSourceLabel(result.image.model, result.image.provenance)}
                        </span>
                      )}
                    </div>
                    {result.image.analysed && result.image.label ? (
                      <>
                        <div className="image-summary">
                          <strong className="num">{formatPercent(result.image.confidence)}</strong>
                          <span>confidence · {titleLabel(result.image.label)}</span>
                        </div>
                        {result.image.condition_score != null && (
                          <p className="image-score">
                            Condition score <strong className="num">{formatPercent(result.image.condition_score)}</strong>
                          </p>
                        )}
                        {result.image.probabilities && (
                          <div className="image-bars">
                            {CLASSES.map((label) => {
                              const value = result.image.probabilities?.[label]
                              return (
                                <div className="image-prob-row" key={`image-${label}`}>
                                  <span>{titleLabel(label)}</span>
                                  <div className="prob-track" aria-hidden="true">
                                    <div className={`prob-fill ${label}`} style={{ width: `${percentNumber(value)}%` }} />
                                  </div>
                                  <span className="num">{formatPercent(value)}</span>
                                </div>
                              )
                            })}
                          </div>
                        )}
                      </>
                    ) : (
                      <div className="unavailable">
                        <strong>{result.image.received ? 'Photo received' : 'No photo supplied'}</strong>
                        <p>{result.image.detail}</p>
                      </div>
                    )}
                  </div>

                  <div className="result-section price-section">
                    <div className="section-title-row">
                      <h5>Estimated value</h5>
                      <span className="source-tag">Estimate only</span>
                    </div>
                    {result.price.available && result.price.estimate != null ? (
                      <>
                        <div className="price-value num">
                          {formatCurrency(result.price.estimate, result.price.currency || 'USD')}
                        </div>
                        <p className="price-note">Model estimate, not an appraisal or a guaranteed sale price.</p>
                        <details className="source-details">
                          <summary>Value model source</summary>
                          <p>
                            {[result.price.selected_model, result.price.fit_split, result.price.visual_feature_source]
                              .filter(Boolean).join(' · ')}
                          </p>
                          {result.price.provenance && <p>{result.price.provenance}</p>}
                        </details>
                      </>
                    ) : (
                      <div className="unavailable">
                        <strong>Value estimate unavailable</strong>
                        <p>{result.price.detail}</p>
                      </div>
                    )}
                  </div>

                  {result.warnings.length > 0 && (
                    <ul className="warning-list">
                      {result.warnings.map((warning, index) => <li key={index}>{warning}</li>)}
                    </ul>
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
