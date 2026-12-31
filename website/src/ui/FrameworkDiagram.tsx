export function FrameworkDiagram() {
  return (
    <figure className="research-figure framework-figure">
      <div className="figure-canvas-wrap">
        <svg
          viewBox="0 0 780 310"
          role="img"
          aria-labelledby="framework-diagram-title framework-diagram-desc"
          className="framework-svg"
        >
          <title id="framework-diagram-title">
            The Common SegPilot Teacher–Student Semi-Supervised Framework
          </title>
          <desc id="framework-diagram-desc">
            Labeled images and trimaps pass through the student network to compute the supervised
            objective Ls. Unlabeled images split into spatially aligned weak and strong views: the
            weak view passes through the exponential moving average teacher to produce pseudo-labels
            and confidence scores, which are gated and weighted before supervising the strong-view
            student prediction via Lu.
          </desc>

          <defs>
            <marker
              id="segpilot-arrow"
              viewBox="0 0 10 8"
              refX="9"
              refY="4"
              markerWidth="7"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 0.5 L 9 4 L 0 7.5 z" fill="#24486a" />
            </marker>
          </defs>

          {/* Supervised branch (top row) */}
          <rect x="20" y="24" width="132" height="50" rx="4" className="fw-box" />
          <text x="86" y="45" textAnchor="middle" className="fw-text">
            Labeled images
          </text>
          <text x="86" y="60" textAnchor="middle" className="fw-text-sub">
            and 3-class trimaps
          </text>

          <line
            x1="154"
            y1="49"
            x2="256"
            y2="49"
            className="fw-arrow"
            markerEnd="url(#segpilot-arrow)"
          />

          <rect x="262" y="24" width="138" height="50" rx="4" className="fw-box" />
          <text x="331" y="46" textAnchor="middle" className="fw-text-strong">
            Student f_θ
          </text>
          <text x="331" y="61" textAnchor="middle" className="fw-text-sub">
            Compact U-Net (1.96M)
          </text>

          <line
            x1="402"
            y1="49"
            x2="558"
            y2="49"
            className="fw-arrow"
            markerEnd="url(#segpilot-arrow)"
          />

          <rect x="564" y="24" width="194" height="50" rx="4" className="fw-box" />
          <text x="661" y="46" textAnchor="middle" className="fw-text-strong">
            Supervised objective L_s
          </text>
          <text x="661" y="61" textAnchor="middle" className="fw-text-sub">
            CE + 0.5 macro soft Dice
          </text>

          <text x="331" y="92" textAnchor="middle" className="fw-annotation">
            shared student weights θ (evaluated at test time)
          </text>

          {/* Unlabeled input (left middle) */}
          <rect x="20" y="158" width="122" height="54" rx="4" className="fw-box" />
          <text x="81" y="181" textAnchor="middle" className="fw-text">
            Unlabeled
          </text>
          <text x="81" y="196" textAnchor="middle" className="fw-text-sub">
            training images
          </text>

          {/* Weak view -> EMA teacher -> Pseudo-labels -> Select & weight */}
          <line
            x1="144"
            y1="173"
            x2="178"
            y2="138"
            className="fw-arrow"
            markerEnd="url(#segpilot-arrow)"
          />

          <rect x="184" y="112" width="96" height="46" rx="4" className="fw-box" />
          <text x="232" y="133" textAnchor="middle" className="fw-text">
            Weak view
          </text>
          <text x="232" y="147" textAnchor="middle" className="fw-text-sub">
            shared flip
          </text>

          <line
            x1="282"
            y1="135"
            x2="306"
            y2="135"
            className="fw-arrow"
            markerEnd="url(#segpilot-arrow)"
          />

          <rect x="312" y="112" width="122" height="46" rx="4" className="fw-box" />
          <text x="373" y="132" textAnchor="middle" className="fw-text-strong">
            EMA teacher f_θ̄
          </text>
          <text x="373" y="147" textAnchor="middle" className="fw-text-sub">
            eval mode, no grad
          </text>

          <line
            x1="436"
            y1="135"
            x2="460"
            y2="135"
            className="fw-arrow"
            markerEnd="url(#segpilot-arrow)"
          />

          <rect x="466" y="112" width="118" height="46" rx="4" className="fw-box" />
          <text x="525" y="132" textAnchor="middle" className="fw-text">
            Pseudo-labels ŷ
          </text>
          <text x="525" y="147" textAnchor="middle" className="fw-text-sub">
            confidence c = max Q
          </text>

          <line
            x1="586"
            y1="135"
            x2="610"
            y2="135"
            className="fw-arrow"
            markerEnd="url(#segpilot-arrow)"
          />

          <rect x="616" y="112" width="142" height="46" rx="4" className="fw-box fw-box-accent" />
          <text x="687" y="132" textAnchor="middle" className="fw-text-strong">
            Select &amp; weight
          </text>
          <text x="687" y="147" textAnchor="middle" className="fw-text-formula">
            w = 1[c ≥ τ] · c^γ
          </text>

          {/* Strong view -> Student -> Weighted objective */}
          <line
            x1="144"
            y1="197"
            x2="178"
            y2="230"
            className="fw-arrow"
            markerEnd="url(#segpilot-arrow)"
          />

          <rect x="184" y="210" width="96" height="46" rx="4" className="fw-box" />
          <text x="232" y="231" textAnchor="middle" className="fw-text">
            Strong view
          </text>
          <text x="232" y="245" textAnchor="middle" className="fw-text-sub">
            photometric jitter
          </text>

          <line
            x1="282"
            y1="233"
            x2="306"
            y2="233"
            className="fw-arrow"
            markerEnd="url(#segpilot-arrow)"
          />

          <rect x="312" y="210" width="122" height="46" rx="4" className="fw-box" />
          <text x="373" y="231" textAnchor="middle" className="fw-text-strong">
            Student f_θ
          </text>
          <text x="373" y="245" textAnchor="middle" className="fw-text-sub">
            dense class logits
          </text>

          <line
            x1="436"
            y1="233"
            x2="610"
            y2="233"
            className="fw-arrow"
            markerEnd="url(#segpilot-arrow)"
          />

          <rect x="616" y="210" width="142" height="46" rx="4" className="fw-box" />
          <text x="687" y="231" textAnchor="middle" className="fw-text-strong">
            Weighted objective L_u
          </text>
          <text x="687" y="245" textAnchor="middle" className="fw-text-sub">
            all-pixel normalized CE
          </text>

          {/* Vertical coupling arrows: EMA update & pixel weight injection */}
          <line
            x1="373"
            y1="206"
            x2="373"
            y2="164"
            className="fw-arrow fw-arrow-dashed"
            markerEnd="url(#segpilot-arrow)"
          />
          <text x="397" y="189" className="fw-annotation">
            EMA (α = 0.99)
          </text>

          <line
            x1="687"
            y1="160"
            x2="687"
            y2="204"
            className="fw-arrow"
            markerEnd="url(#segpilot-arrow)"
          />

          {/* Bottom optimization summary bar */}
          <line x1="20" y1="274" x2="758" y2="274" stroke="#dbd8d0" strokeWidth="1" />
          <text x="390" y="294" textAnchor="middle" className="fw-footer-formula">
            Student update: L_total = L_s + λ(t) L_u   |   EMA teacher update: θ̄ ← α θ̄ + (1 − α) θ
          </text>
        </svg>
      </div>
      <figcaption className="figure-caption">
        <strong>Figure 1. The common SegPilot teacher–student framework.</strong> Labeled images and
        three-class trimaps supply the supervised objective <em>L</em>
        <sub>s</sub>. Spatially aligned weak-view EMA teacher predictions determine pseudo-labels{' '}
        <em>ŷ</em> and pixel weights <em>w</em>, supervising the student on a photometrically
        perturbed strong view via <em>L</em>
        <sub>u</sub>. Controlled experiments vary only the weighting rule while holding student
        architecture and labeled updates fixed.
      </figcaption>
    </figure>
  )
}
