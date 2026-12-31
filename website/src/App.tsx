import { useEffect, useState } from 'react'
import type { InferenceEngine } from './contracts'
import { createEngine } from './core/engine'
import { ContractHarness } from './ui/ContractHarness'
import './styles/base.css'

export default function App() {
  const [engine, setEngine] = useState<InferenceEngine>()
  const [error, setError] = useState('')
  useEffect(() => {
    let active = true
    let instance: InferenceEngine | undefined
    void createEngine().then((value) => {
      if (!active) { value.dispose(); return }
      instance = value
      setEngine(value)
    }).catch(() => { if (active) setError('Could not initialize the inference engine.') })
    return () => { active = false; instance?.dispose() }
  }, [])
  return <main>
    <header>
      <h1>SegPilot: Confidence and Label Efficiency in Semi-Supervised Semantic Segmentation</h1>
      <p>Zecheng Qiu, Qinruo Liu, and Zihan Qu</p>
      <p>Computer Vision (CS460) course project · Macau University of Science and Technology</p>
      <p><a className="button" href="https://github.com/aaron-z-chiu/SegPilot">View source on GitHub</a></p>
    </header>
    {error ? <p role="alert">{error}</p> : engine ? <ContractHarness engine={engine} /> : <p role="status">Initializing…</p>}
  </main>
}
