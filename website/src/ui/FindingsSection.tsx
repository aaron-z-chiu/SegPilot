import type { ModelInfo } from '../contracts'
import pseudoCoverageSvg from './figures/pseudo-confidence-coverage.svg'
import teacherReliabilitySvg from './figures/teacher-reliability.svg'
import validationMiouSvg from './figures/validation-miou-comparison.svg'
import {
  buildAblationModels,
  buildBudgetPairs,
  buildCoreSeed42Models,
  buildPrincipalPairs,
  formatMethodName,
  formatPercent,
  formatSignedPoints,
  research,
} from './modelCatalogView'

export function FindingsSection({ models }: { models: readonly ModelInfo[] }) {
  const principalPairs = buildPrincipalPairs(models)
  const { core60, historical20 } = buildCoreSeed42Models(models)
  const budgetPairs = buildBudgetPairs(models)
  const ablationRows = buildAblationModels(models)

  const supSummary = research.principal.find((p) => p.method === 'supervised')
  const confSummary = research.principal.find((p) => p.method === 'confidence')
  const testImageCount = models[0]?.metrics.imageCount ?? 3669

  return (
    <section id="findings" className="academic-section" aria-labelledby="findings-heading">
      <div className="section-prose">
        <h2 id="findings-heading">Experimental Findings</h2>
        <p className="section-lead">
          Quantitative benchmarks below report official test-split evaluations (
          <em>n</em> = {testImageCount.toLocaleString()} images; 240,451,584 pixels) using the
          selected student checkpoints locked prior to final test evaluation.
        </p>

        <div className="callout-note">
          <strong>Dataset-level metrics vs. single-image demonstration:</strong> All IoU, macro
          Dice, and Boundary F1 values in these tables are accumulated across the full{' '}
          {testImageCount.toLocaleString()}-image official test split using whole-split confusion
          matrices. They characterize aggregate dataset performance and should not be conflated with
          individual image predictions in the interactive viewer above.
        </div>

        <h3>1. Principal Three-Seed Comparison (10% Labels, 60 Epochs)</h3>
        <p>
          Across three independent training seeds (42, 43, and 44) sharing the same 10% labeled
          subset (294 images) and 2,220 labeled student updates, confidence weighting achieves{' '}
          <strong>
            {confSummary
              ? `${formatPercent(confSummary.meanIoU)} ± ${formatPercent(confSummary.sampleSd)}`
              : '61.86% ± 0.71%'}
          </strong>{' '}
          test mIoU compared with{' '}
          <strong>
            {supSummary
              ? `${formatPercent(supSummary.meanIoU)} ± ${formatPercent(supSummary.sampleSd)}`
              : '61.70% ± 0.70%'}
          </strong>{' '}
          for supervised learning—a paired mean difference of{' '}
          <strong>
            {formatSignedPoints(research.pairedMeanIoUDifference)} (sample SD{' '}
            {(research.pairedMeanIoUSampleSd * 100).toFixed(2)} pp)
          </strong>
          . The positive average is small, variable across seeds, and concentrated in seed 43, while
          uncertain-class IoU is lower under confidence weighting in all three paired runs. Neither
          consistent superiority nor statistical equivalence is claimed.
        </p>
      </div>

      <div className="table-scroll">
        <table className="scientific-table">
          <caption>
            <strong>Table 1.</strong> Principal repeated-seed comparison on the official test split
            (10% labeled budget, 60 epochs, CE weight 1×). Values reported as percentages.
          </caption>
          <thead>
            <tr>
              <th scope="col">Seed / Summary</th>
              <th scope="col">Method</th>
              <th scope="col" className="num-col">Best Ep</th>
              <th scope="col" className="num-col">Test mIoU</th>
              <th scope="col" className="num-col">Macro Dice</th>
              <th scope="col" className="num-col">FG IoU</th>
              <th scope="col" className="num-col">BG IoU</th>
              <th scope="col" className="num-col">Uncertain IoU</th>
              <th scope="col" className="num-col">Contour BF1</th>
              <th scope="col" className="num-col">Paired Δ mIoU</th>
            </tr>
          </thead>
          <tbody>
            {principalPairs.map(({ seed, supervised, confidence, deltaMeanIoU }) => (
              <FragmentPairRows
                key={seed}
                seed={seed}
                supervised={supervised}
                confidence={confidence}
                deltaMeanIoU={deltaMeanIoU}
              />
            ))}
          </tbody>
          {supSummary && confSummary && (
            <tfoot>
              <tr>
                <th scope="row" rowSpan={2}>
                  3-Seed Mean ± SD
                </th>
                <td>Supervised</td>
                <td className="num-col">—</td>
                <td className="num-col strong-num">
                  {formatPercent(supSummary.meanIoU)} ± {(supSummary.sampleSd * 100).toFixed(2)}%
                </td>
                <td className="num-col" colSpan={5}>
                  Seeds {supSummary.seeds.join(', ')} (n = {supSummary.sampleCount} runs)
                </td>
                <td className="num-col" rowSpan={2}>
                  <strong>{formatSignedPoints(research.pairedMeanIoUDifference)}</strong>
                  <span className="table-subnote">
                    ± {(research.pairedMeanIoUSampleSd * 100).toFixed(2)} pp
                  </span>
                </td>
              </tr>
              <tr>
                <td>Confidence Weighting</td>
                <td className="num-col">—</td>
                <td className="num-col strong-num">
                  {formatPercent(confSummary.meanIoU)} ± {(confSummary.sampleSd * 100).toFixed(2)}%
                </td>
                <td className="num-col" colSpan={5}>
                  Seeds {confSummary.seeds.join(', ')} (n = {confSummary.sampleCount} runs)
                </td>
              </tr>
            </tfoot>
          )}
        </table>
      </div>

      <div className="section-prose">
        <h3>2. Core Method Controls and Training Horizon (10% Labels, Seed 42)</h3>
        <p>
          An initial 20-epoch supervised baseline reached only 50.17% test mIoU because its cosine
          schedule decayed to zero learning rate after 740 updates. Establishing a fresh 60-epoch
          reference (2,220 labeled updates) raised supervised mIoU to 61.23%. Under that converged
          reference, unconditional naive pseudo-labeling degrades performance by 2.71 percentage
          points (58.53%), whereas hard thresholding (61.26%) and confidence weighting (61.03%)
          avoid that degradation without surpassing supervision in seed 42.
        </p>
      </div>

      <div className="table-scroll">
        <table className="scientific-table">
          <caption>
            <strong>Table 2.</strong> Four-method core comparison at 10% labels (seed 42, 60 epochs)
            alongside the separately preserved historical 20-epoch development baseline.
          </caption>
          <thead>
            <tr>
              <th scope="col">Configuration</th>
              <th scope="col" className="num-col">Horizon</th>
              <th scope="col" className="num-col">Selected Ep</th>
              <th scope="col" className="num-col">Test mIoU</th>
              <th scope="col" className="num-col">Macro Dice</th>
              <th scope="col" className="num-col">FG IoU</th>
              <th scope="col" className="num-col">BG IoU</th>
              <th scope="col" className="num-col">Uncertain IoU</th>
              <th scope="col" className="num-col">Contour BF1</th>
            </tr>
          </thead>
          <tbody>
            {core60.map((m) => (
              <tr key={m.id}>
                <th scope="row">{formatMethodName(m.method)}</th>
                <td className="num-col">{m.epochs} ep</td>
                <td className="num-col">{m.selectedEpoch}</td>
                <td className="num-col strong-num">{formatPercent(m.metrics.meanIoU)}</td>
                <td className="num-col">{formatPercent(m.metrics.macroDice)}</td>
                <td className="num-col">{formatPercent(m.metrics.classIoU[0])}</td>
                <td className="num-col">{formatPercent(m.metrics.classIoU[1])}</td>
                <td className="num-col">{formatPercent(m.metrics.classIoU[2])}</td>
                <td className="num-col">{formatPercent(m.metrics.boundaryF1)}</td>
              </tr>
            ))}
            {historical20 && (
              <tr className="historical-row">
                <th scope="row">
                  Supervised <span className="row-badge">Historical 20-ep baseline</span>
                </th>
                <td className="num-col">{historical20.epochs} ep</td>
                <td className="num-col">{historical20.selectedEpoch}</td>
                <td className="num-col strong-num">{formatPercent(historical20.metrics.meanIoU)}</td>
                <td className="num-col">{formatPercent(historical20.metrics.macroDice)}</td>
                <td className="num-col">{formatPercent(historical20.metrics.classIoU[0])}</td>
                <td className="num-col">{formatPercent(historical20.metrics.classIoU[1])}</td>
                <td className="num-col">{formatPercent(historical20.metrics.classIoU[2])}</td>
                <td className="num-col">{formatPercent(historical20.metrics.boundaryF1)}</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {/* Existing research figures grid */}
      <div className="figures-grid-two">
        <figure className="research-figure">
          <div className="figure-canvas-wrap">
            <img
              src={validationMiouSvg}
              alt="Line plot of validation mIoU across 60 epochs at 10% labels, seed 42, showing Supervised, Confidence weighted, and Fixed threshold converging near 0.60 while Naive pseudo-labeling trails near 0.575."
              loading="lazy"
            />
          </div>
          <figcaption className="figure-caption">
            <strong>Figure 2. Core validation mIoU trajectory (10% labels, seed 42).</strong>{' '}
            Confidence gating prevents the accuracy drop of unconditional naive pseudo-labeling,
            converging closely alongside matched 60-epoch supervision on the validation split (
            <em>n</em> = 736).
          </figcaption>
        </figure>

        <figure className="research-figure">
          <div className="figure-canvas-wrap">
            <img
              src={teacherReliabilitySvg}
              alt="Reliability diagram plotting pixel accuracy in bin against mean confidence in bin on clean validation data for confidence and fixed-threshold EMA teachers, showing curves below the diagonal perfect calibration line."
              loading="lazy"
            />
          </div>
          <figcaption className="figure-caption">
            <strong>
              Figure 3. Post-training EMA teacher calibration (clean validation split, <em>n</em> =
              736).
            </strong>{' '}
            Both confidence-controlled teachers lie below the identity diagonal (10-bin ECE ≈ 0.069):
            selected interior pixels exceed 89% accuracy, whereas true uncertain-band selection
            accuracy reaches only 39.5%.
          </figcaption>
        </figure>
      </div>

      <figure className="research-figure">
        <div className="figure-canvas-wrap">
          <img
            src={pseudoCoverageSvg}
            alt="Three-panel training trajectory showing selected pixel coverage, mean teacher confidence, and mean effective pixel weight over 60 epochs for Confidence weighted, Naive pseudo-labeling, and Fixed threshold."
            loading="lazy"
          />
        </div>
        <figcaption className="figure-caption">
          <strong>
            Figure 4. Unlabeled pixel selection and weighting dynamics (10% labels, seed 42 training
            diagnostics).
          </strong>{' '}
          At τ = 0.8, selected pixel coverage rises gradually from 0% after warmup to ~79% in the
          final ten epochs, while squared confidence weighting (<em>c</em>
          <sup>2</sup>) moderates mean effective weight relative to hard thresholding.
        </figcaption>
      </figure>

      <div className="section-prose">
        <h3>3. Annotation-Budget Scaling and Controlled Ablations</h3>
        <p>
          Evaluating fixed thresholding against matched supervision across 5% (147 images), 10% (294
          images), and 20% (588 images) annotation budgets shows strong gains with additional labels
          and gradient updates, but no consistent semi-supervised advantage (−1.17 pp at 5%, +0.02
          pp at 10%, and −0.06 pp at 20%).
        </p>
        <p>
          Two targeted ablations at 10% labels (seed 42) clarify the mechanism. First, lowering the
          confidence gate from τ = 0.8 to τ = 0.6 raises late unlabeled coverage above 91% yet
          slightly reduces test mIoU (61.03% → 60.86%). Second, doubling the labeled cross-entropy
          weight on the uncertain class raises confidence-weighted mIoU to <strong>63.35%</strong>,
          but a prospectively registered <strong>matched supervised CE ×2 control</strong> already
          reaches <strong>63.10%</strong>—demonstrating that nearly all of the ~2.1 pp gain stems
          from reweighting the labeled objective rather than unlabeled pseudo-labeling, while
          geometric Foreground-Contour Boundary F1 remains unchanged near 30%.
        </p>
      </div>

      <div className="tables-dual-stack">
        <div className="table-scroll">
          <table className="scientific-table">
            <caption>
              <strong>Table 3.</strong> Annotation-budget scaling on the official test split (seed
              42, 60 epochs per budget). Cross-budget differences combine label count and update
              steps.
            </caption>
            <thead>
              <tr>
                <th scope="col">Label Budget</th>
                <th scope="col" className="num-col">Labeled Images</th>
                <th scope="col" className="num-col">Updates</th>
                <th scope="col" className="num-col">Supervised mIoU</th>
                <th scope="col" className="num-col">Fixed Threshold mIoU</th>
                <th scope="col" className="num-col">Threshold − Sup.</th>
              </tr>
            </thead>
            <tbody>
              {budgetPairs.map((row) => (
                <tr key={row.budget}>
                  <th scope="row">{row.budget}% budget</th>
                  <td className="num-col">{row.labeledImages}</td>
                  <td className="num-col">{row.updates.toLocaleString()}</td>
                  <td className="num-col">{formatPercent(row.supervised.metrics.meanIoU)}</td>
                  <td className="num-col">{formatPercent(row.threshold.metrics.meanIoU)}</td>
                  <td className="num-col mono-cell">{formatSignedPoints(row.deltaMeanIoU)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="table-scroll">
          <table className="scientific-table">
            <caption>
              <strong>Table 4.</strong> Threshold and uncertain-class objective controls on the
              official test split (10% labels, seed 42, 60 epochs). Note how uncertain-band IoU rises
              under CE ×2 while geometric Contour BF1 stays near 30%.
            </caption>
            <thead>
              <tr>
                <th scope="col">Ablation / Control Recipe</th>
                <th scope="col">Mechanism Tested</th>
                <th scope="col" className="num-col">Test mIoU</th>
                <th scope="col" className="num-col">Uncertain IoU</th>
                <th scope="col" className="num-col">Contour BF1</th>
              </tr>
            </thead>
            <tbody>
              {ablationRows.map(({ model, title, controlNote }) => (
                <tr key={model.id}>
                  <th scope="row">{title}</th>
                  <td>{controlNote}</td>
                  <td className="num-col strong-num">{formatPercent(model.metrics.meanIoU)}</td>
                  <td className="num-col">{formatPercent(model.metrics.classIoU[2])}</td>
                  <td className="num-col">{formatPercent(model.metrics.boundaryF1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  )
}

function FragmentPairRows({
  seed,
  supervised,
  confidence,
  deltaMeanIoU,
}: {
  seed: number
  supervised: ModelInfo
  confidence: ModelInfo
  deltaMeanIoU: number
}) {
  return (
    <>
      <tr className="pair-group-start">
        <th scope="row" rowSpan={2}>
          Seed {seed}
        </th>
        <td>Supervised</td>
        <td className="num-col">{supervised.selectedEpoch}</td>
        <td className="num-col">{formatPercent(supervised.metrics.meanIoU)}</td>
        <td className="num-col">{formatPercent(supervised.metrics.macroDice)}</td>
        <td className="num-col">{formatPercent(supervised.metrics.classIoU[0])}</td>
        <td className="num-col">{formatPercent(supervised.metrics.classIoU[1])}</td>
        <td className="num-col">{formatPercent(supervised.metrics.classIoU[2])}</td>
        <td className="num-col">{formatPercent(supervised.metrics.boundaryF1)}</td>
        <td className="num-col mono-cell" rowSpan={2}>
          {formatSignedPoints(deltaMeanIoU)}
        </td>
      </tr>
      <tr>
        <td>Confidence Weighting</td>
        <td className="num-col">{confidence.selectedEpoch}</td>
        <td className="num-col">{formatPercent(confidence.metrics.meanIoU)}</td>
        <td className="num-col">{formatPercent(confidence.metrics.macroDice)}</td>
        <td className="num-col">{formatPercent(confidence.metrics.classIoU[0])}</td>
        <td className="num-col">{formatPercent(confidence.metrics.classIoU[1])}</td>
        <td className="num-col">{formatPercent(confidence.metrics.classIoU[2])}</td>
        <td className="num-col">{formatPercent(confidence.metrics.boundaryF1)}</td>
      </tr>
    </>
  )
}
