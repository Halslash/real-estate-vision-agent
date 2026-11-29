import { StrictMode, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { api } from './api'
import { Analyzer } from './components/Analyzer'
import { Hero } from './components/Hero'
import { Footer, Navbar } from './components/Navbar'
import { Methodology } from './components/Methodology'
import './index.css'

function App() {
  const [badge, setBadge] = useState<'loading' | 'demo' | 'partial' | 'live'>('loading')

  useEffect(() => {
    api.status().then((status) => {
      const models = Object.values(status.models)
      if (status.demo_mode) setBadge('demo')
      else if (models.every((model) => model.available)) setBadge('live')
      else setBadge('partial')
    }).catch(() => setBadge('demo'))
  }, [])

  return (
    <>
      <Navbar badge={badge} />
      <main>
        <Hero />
        <Analyzer />
        <Methodology />
      </main>
      <Footer />
    </>
  )
}

createRoot(document.getElementById('root')!).render(
  <StrictMode><App /></StrictMode>,
)
