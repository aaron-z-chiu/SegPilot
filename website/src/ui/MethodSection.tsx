import type { SegmentationClass } from '../contracts'
import { FrameworkDiagram } from './FrameworkDiagram'
import { formatClassLabel } from './modelCatalogView'

export function MethodSection({ classes }: { classes: readonly SegmentationClass[] }) {
  return (
    <section id="method" className="academic-section" aria-labelledby="method-heading">
      <div className="section-prose">
        <h2 id="method-heading">Method Overview</h2>
        <p className="section-lead">
          SegPilot studies dense pseudo-label selection under scarce pixel annotations, isolating
          the effect of confidence thresholds and confidence-squared pixel weighting within a fixed
          teacher–student optimization protocol.
        </p>

        <h3>1. Three-Class Trimap Task and Metric Distinction</h3>
        <p>
          Experiments use the Oxford-IIIT Pet Dataset resized to 256 × 256 pixels, partitioned into
          2,944 training images, 736 breed-stratified validation images, and 3,669 official test
          images. Nested labeled subsets contain 147 (5%), 294 (10%), and 588 (20%) annotated
          training images; remaining training masks are withheld strictly from semi-supervised
          optimization.
        </p>
        <p>
          Original trimap values 1, 2, and 3 map to model indices 0, 1, and 2 across three
          supervised classes:
        </p>

        <ul className="method-class-list">
          {classes.map((cls) => (
            <li key={cls.id}>
              <span
                className="legend-swatch"
                style={{ backgroundColor: `rgb(${cls.rgb.join(',')})` }}
                aria-hidden="true"
              />
              <div>
                <strong>
                  Class {cls.id} — {formatClassLabel(cls)}:
                </strong>{' '}
                {cls.id === 0 && 'Interior pet pixels (original trimap label 1).'}
                {cls.id === 1 && 'Exterior background pixels (original trimap label 2).'}
                {cls.id === 2 &&
                  'Ambiguous boundary band documented in the Oxford annotation specification as "not classified" (original trimap label 3), modeled explicitly as a third semantic category rather than an ignored index.'}
              </div>
            </li>
          ))}
        </ul>

        <div className="callout-note">
          <strong>Uncertain trimap region vs. geometric contour accuracy:</strong> Class 2 occupies
          a wide annotated transition band around pet silhouettes and fur, not a one-pixel contour.
          SegPilot therefore evaluates two distinct properties: <em>Uncertain-class IoU</em>{' '}
          (region overlap on annotated class 2) and <em>Foreground-Contour Boundary F1</em>{' '}
          (symmetric matching within 2-pixel Euclidean tolerance on the morphological boundary of
          class 0, computed as foreground minus its 3 × 3 binary erosion). Improving one does not
          automatically improve the other.
        </div>

        <h3>2. Teacher–Student Architecture and Supervision Rules</h3>
        <p>
          Every experiment trains the same 1,964,131-parameter compact U-Net (base width 16, depth
          4, GroupNorm, bilinear decoder upsampling) from scratch without external pretraining.
          Labeled batches minimize pixelwise cross-entropy plus 0.5 × macro soft Dice loss. In
          semi-supervised runs, an exponential moving average (EMA) teacher (decay α = 0.99)
          predicts class probabilities <em>Q</em> on a weakly augmented unlabeled view after a
          shared horizontal flip, supervising the student network on a photometrically perturbed
          strong view after one labeled-only warmup epoch and a five-epoch linear ramp of λ(t) to 1.
          Validation selection and final test evaluation always use the student network{' '}
          <em>f</em>
          <sub>θ</sub>, never substituting the EMA teacher.
        </p>
      </div>

      <FrameworkDiagram />

      <div className="section-prose">
        <p>
          Let <em>ŷ</em>
          <sub>i</sub> = arg max<sub>c</sub> <em>Q</em>
          <sub>i,c</sub> denote the teacher’s predicted class at unlabeled pixel <em>i</em> and{' '}
          <em>c</em>
          <sub>i</sub> = max<sub>c</sub> <em>Q</em>
          <sub>i,c</sub> denote its maximum softmax confidence. Unlabeled cross-entropy is
          normalized by all <em>N</em>
          <sub>u</sub> image pixels so sparse early selection naturally scales down the effective
          unsupervised gradient rather than amplifying noisy pixels:
        </p>
      </div>

      <div className="table-scroll">
        <table className="scientific-table">
          <caption>
            Summary of compared supervision objectives under identical student architecture and
            labeled-update schedules.
          </caption>
          <thead>
            <tr>
              <th scope="col">Method</th>
              <th scope="col">Unlabeled Pixel Weight w_i</th>
              <th scope="col">Default Settings</th>
              <th scope="col">Role in Experimental Protocol</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Supervised Learning</th>
              <td className="mono-cell">L_u = 0 (labeled only)</td>
              <td className="mono-cell">CE + 0.5 soft Dice</td>
              <td>Matched labeled-update reference across budgets and seeds</td>
            </tr>
            <tr>
              <th scope="row">Naive Pseudo-Labeling</th>
              <td className="mono-cell">w_i = 1</td>
              <td className="mono-cell">All N_u pixels active</td>
              <td>Unconditional teacher-target control (tests confirmation noise)</td>
            </tr>
            <tr>
              <th scope="row">Fixed Thresholding</th>
              <td className="mono-cell">w_i = 1[c_i ≥ τ]</td>
              <td className="mono-cell">τ = 0.8</td>
              <td>Hard confidence gate without magnitude reweighting</td>
            </tr>
            <tr>
              <th scope="row">Confidence Weighting</th>
              <td className="mono-cell">w_i = 1[c_i ≥ τ] · c_i^γ</td>
              <td className="mono-cell">τ = 0.8, γ = 2 (ablated τ = 0.6)</td>
              <td>Attenuates near-threshold targets via squared confidence</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  )
}
