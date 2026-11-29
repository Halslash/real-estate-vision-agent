import { motion } from 'framer-motion'
import { Reveal } from './Navbar'

export function Hero() {
  return (
    <section className="hero" id="top">
      <div className="container hero-grid">
        <motion.div initial={{ opacity: 0, x: -20 }} animate={{ opacity: 1, x: 0 }} transition={{ duration: 0.6 }}>
          <span className="hero-context">Academic data mining</span>
          <h1>Real-estate data mining,<br /><span>without guesswork.</span></h1>
          <p className="lede">
            ProTech studies real-estate data with structured condition classification,
            MobileNetV2 image scoring and a regression pipeline that combines both signals.
            See live inference, documented metrics and the limits of each result.
          </p>
          <div className="hero-stats">
            <div className="hero-stat">
              <div className="value">51.08%</div>
              <div className="label">Test macro F1</div>
            </div>
            <div className="hero-stat">
              <div className="value">3</div>
              <div className="label">Condition classes</div>
            </div>
            <div className="hero-stat">
              <div className="value">2,308</div>
              <div className="label">Sealed test rows</div>
            </div>
          </div>
        </motion.div>

        <Reveal delay={0.15}>
          <div className="hero-card">
            <div className="hero-card-head">
              <strong>How the model sees a home</strong>
              <span>Seed 43 · tabular</span>
            </div>
            {[
              { label: 'Low', value: 0.51 },
              { label: 'Average', value: 0.31 },
              { label: 'High', value: 0.18 },
            ].map((row) => (
              <div className="bar-row" key={row.label}>
                <span className="bar-label">{row.label}</span>
                <div className="bar-track">
                  <motion.div
                    className="bar-fill"
                    initial={{ width: 0 }}
                    whileInView={{ width: `${row.value * 100}%` }}
                    viewport={{ once: true }}
                    transition={{ duration: 1, ease: 'easeOut' }}
                  />
                </div>
                <span className="bar-value">{Math.round(row.value * 100)}%</span>
              </div>
            ))}
            <div className="hero-card-note">
              Illustrative distribution only. Live probabilities come from the real
              checkpoint when you run an analysis below.
            </div>
          </div>
        </Reveal>
      </div>
    </section>
  )
}
