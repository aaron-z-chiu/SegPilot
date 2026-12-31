import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'

export default defineConfig(({ command, mode }) => {
  const engine = loadEnv(mode, process.cwd()).VITE_SEGPILOT_ENGINE
  if (engine && engine !== 'mock' && engine !== 'real') {
    throw new Error('VITE_SEGPILOT_ENGINE must be mock or real')
  }
  if (command === 'build' && engine === 'mock') {
    throw new Error('Mock inference is available only on the Vite development server')
  }
  return { plugins: [react()] }
})
