import { useEffect, useState } from 'react'
import { motion } from 'framer-motion'
import { api } from '../api'
import type { ModelInfo } from '../types'
import { Reveal } from './Navbar'

const FALLBACK: ModelInfo = {
  description: 'Metrics are loaded from the API.',
  label_names: ['low', 'average', 'high'],
  tabular_input_features: ['bed', 'bath', 'city_id'],
  metrics: [],
  documented_limitations: [],
}

export function Methodology() {
  const [info, setInfo] = useState<ModelInfo>(FALLBACK)

  useEffect(() => {
    api.modelInfo().then(setInfo).catch(() => {})
  }, [])

  return (
    <section className="section" id="methodology">
      <div className="container">
        <Reveal>
          <div className="section-head">
            <h2>Documented results</h2>
            <p>{info.description}</p>
          </div>
        </Reveal>

        <div className="metric-grid">
          {info.metrics.map((metric, index) => (
            <Reveal key={`${metric.name}-${index}`} delay={index * 0.05}>
              <motion.div className="metric-card" whileHover={{ y: -3 }}>
                <div className="metric-value">{metric.value}</div>
                <div className="metric-name">{metric.name.replace(/_/g, ' ')}</div>
                <span className="metric-split">{metric.split.replace(/_/g, ' ')}</span>
              </motion.div>
            </Reveal>
          ))}
        </div>

        {info.documented_limitations.length > 0 && (
          <Reveal>
            <div className="limitations">
              {info.documented_limitations.map((item, i) => (
                <div className="limitation" key={i}>
                  <span className="dot">◆</span>
                  <span>{item}</span>
                </div>
              ))}
            </div>
          </Reveal>
        )}
      </div>
    </section>
  )
}
