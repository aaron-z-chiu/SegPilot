import { useEffect, useRef, useState } from 'react'

type SectionId = 'demo' | 'method' | 'findings'

const NAV_ITEMS: readonly { id: SectionId; label: string }[] = [
  { id: 'demo', label: 'Interactive Demo' },
  { id: 'method', label: 'Method Overview' },
  { id: 'findings', label: 'Experimental Findings' },
]

export function TopNavBar() {
  const [activeId, setActiveId] = useState<SectionId>('demo')
  const barRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    let rafId = 0

    const computeActiveSection = () => {
      rafId = 0
      const barHeight = barRef.current?.offsetHeight ?? 45
      const activationLine = barHeight + 72

      const doc = document.documentElement
      if (window.innerHeight + window.scrollY >= doc.scrollHeight - 24) {
        setActiveId('findings')
        return
      }

      let current: SectionId = 'demo'
      for (const item of NAV_ITEMS) {
        const el = document.getElementById(item.id)
        if (el && el.getBoundingClientRect().top <= activationLine) {
          current = item.id
        }
      }
      setActiveId(current)
    }

    const scheduleUpdate = () => {
      if (rafId === 0) {
        rafId = window.requestAnimationFrame(computeActiveSection)
      }
    }

    computeActiveSection()
    window.addEventListener('scroll', scheduleUpdate, { passive: true })
    window.addEventListener('resize', scheduleUpdate, { passive: true })
    window.addEventListener('hashchange', scheduleUpdate)

    return () => {
      if (rafId !== 0) {
        window.cancelAnimationFrame(rafId)
      }
      window.removeEventListener('scroll', scheduleUpdate)
      window.removeEventListener('resize', scheduleUpdate)
      window.removeEventListener('hashchange', scheduleUpdate)
    }
  }, [])

  return (
    <div ref={barRef} className="sticky-topbar">
      <div className="topbar-inner">
        <a
          href="#top"
          className="topbar-wordmark"
          onClick={(event) => {
            if (
              event.button === 0 &&
              !event.metaKey &&
              !event.ctrlKey &&
              !event.shiftKey &&
              !event.altKey &&
              window.location.hash === '#top'
            ) {
              event.preventDefault()
              const prefersReducedMotion = window.matchMedia(
                '(prefers-reduced-motion: reduce)',
              ).matches
              window.scrollTo({ top: 0, behavior: prefersReducedMotion ? 'auto' : 'smooth' })
            }
          }}
        >
          SegPilot
        </a>
        <div className="topbar-links">
          <nav className="section-nav" aria-label="Page sections">
            {NAV_ITEMS.map((item) => {
              const isActive = activeId === item.id
              return (
                <a
                  key={item.id}
                  href={`#${item.id}`}
                  className={isActive ? 'nav-link-active' : undefined}
                  aria-current={isActive ? 'location' : undefined}
                >
                  {item.label}
                </a>
              )
            })}
          </nav>
          <span className="topbar-divider" aria-hidden="true" />
          <a
            className="topbar-github-link"
            href="https://github.com/aaron-z-chiu/SegPilot"
            target="_blank"
            rel="noopener noreferrer"
            aria-label="GitHub repository"
          >
            <svg
              aria-hidden="true"
              viewBox="0 0 16 16"
              width="14"
              height="14"
              fill="currentColor"
            >
              <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z" />
            </svg>
            <span>GitHub</span>
          </a>
        </div>
      </div>
    </div>
  )
}

export function HeaderSection() {
  return (
    <header className="site-header">
      <h1>
        SegPilot: Confidence and Label Efficiency in Semi-Supervised Semantic Segmentation
      </h1>
      <p className="authors-line">
        <span>Zecheng Qiu</span>, <span>Qinruo Liu</span>, and <span>Zihan Qu</span>
      </p>
      <p className="affiliation-line">
        Computer Vision (CS460) Course Project · Macau University of Science and Technology
      </p>
      <p className="project-intro">
        SegPilot investigates confidence-based pseudo-labeling and label efficiency in
        semi-supervised semantic segmentation on Oxford-IIIT Pet through 15 controlled training runs
        using a compact U-Net.
      </p>
    </header>
  )
}
