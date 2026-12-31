import { useEffect, useState } from 'react'
import type { InferenceEngine } from './contracts'
import { classes as catalogClasses, models as catalogModels } from './core/catalog'
import { createEngine } from './core/engine'
import { FindingsSection } from './ui/FindingsSection'
import { FooterSection } from './ui/FooterSection'
import { HeaderSection, TopNavBar } from './ui/HeaderSection'
import { InteractiveDemo } from './ui/InteractiveDemo'
import { MethodSection } from './ui/MethodSection'
import './styles/base.css'

export default function App() {
  const [engine, setEngine] = useState<InferenceEngine>()
  const [initError, setInitError] = useState('')

  useEffect(() => {
    let active = true
    let instance: InferenceEngine | undefined

    void createEngine()
      .then((value) => {
        if (!active) {
          value.dispose()
          return
        }
        instance = value
        setEngine(value)
      })
      .catch(() => {
        if (active) {
          setInitError('Could not initialize the browser inference engine.')
        }
      })

    return () => {
      active = false
      instance?.dispose()
    }
  }, [])

  const displayClasses = engine?.classes ?? catalogClasses
  const displayModels = engine?.models ?? catalogModels

  return (
    <div className="page-shell">
      <TopNavBar />
      <main className="academic-container">
        <HeaderSection />

        {initError ? (
          <section id="demo" className="demo-section" aria-label="Interactive demonstration error">
            <div className="error-alert" role="alert">
              <strong>Engine initialization error:</strong> {initError}
            </div>
          </section>
        ) : engine ? (
          <InteractiveDemo engine={engine} />
        ) : (
          <section id="demo" className="demo-section" aria-busy="true">
            <div className="workbench-card initializing-box" role="status">
              Loading interactive segmentation workbench…
            </div>
          </section>
        )}

        <MethodSection classes={displayClasses} />
        <FindingsSection models={displayModels} />
        <FooterSection />
      </main>
    </div>
  )
}
