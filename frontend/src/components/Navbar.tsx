import { motion } from 'framer-motion'

interface Props {
  badge: 'loading' | 'demo' | 'partial' | 'live'
}

const LABELS = {
  loading: 'Connecting…',
  demo: 'Demo mode',
  partial: 'Partial model',
  live: 'Live model',
}

export function Navbar({ badge }: Props) {
  return (
    <nav className="nav">
      <div className="container nav-inner">
        <a href="#top" className="brand">
          <span className="brand-mark">C</span>
          CasaScope
        </a>
        <div className="nav-links">
          <a href="#analyze">Analyze</a>
          <a href="#methodology">Methodology</a>
          <a href="#results">Results</a>
        </div>
        <span className={`nav-badge ${badge === 'demo' || badge === 'partial' ? 'demo' : ''}`}>
          {LABELS[badge]}
        </span>
      </div>
    </nav>
  )
}

export function Footer() {
  return (
    <footer className="footer">
      <div className="container footer-inner">
        <span>CasaScope — university demo. All metrics are documented, none are recomputed on this site.</span>
        <span>Built on validated experiments · Not investment advice</span>
      </div>
    </footer>
  )
}

export function Reveal({ children, delay = 0 }: { children: React.ReactNode; delay?: number }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 24 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: '-60px' }}
      transition={{ duration: 0.55, delay }}
    >
      {children}
    </motion.div>
  )
}
