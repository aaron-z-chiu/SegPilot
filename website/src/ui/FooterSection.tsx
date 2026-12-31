export function FooterSection() {
  return (
    <footer className="site-footer">
      <div className="footer-grid">
        <div className="footer-col">
          <p className="footer-heading">Project Attribution</p>
          <p>
            <strong>SegPilot:</strong> Confidence and Label Efficiency in Semi-Supervised Semantic
            Segmentation.
          </p>
          <p>
            Zecheng Qiu, Qinruo Liu, and Zihan Qu · Computer Vision (CS460) Course Project, Macau
            University of Science and Technology.
          </p>
        </div>

        <div className="footer-col">
          <p className="footer-heading">Dataset &amp; Privacy</p>
          <p>
            Experimental benchmarks use the{' '}
            <a
              href="https://www.robots.ox.ac.uk/~vgg/data/pets/"
              target="_blank"
              rel="noopener noreferrer"
            >
              Oxford-IIIT Pet Dataset
            </a>{' '}
            (Parkhi et al., CVPR 2012). Bundled demonstration images use verified public-domain or
            CC0 sources outside the benchmark dataset.
          </p>
          <p>
            Interactive image decoding, segmentation, and PNG generation execute locally in the
            browser without analytics, telemetry, or external uploads.
          </p>
        </div>

        <div className="footer-col footer-col-links">
          <p className="footer-heading">Source Repository</p>
          <p>
            <a
              href="https://github.com/aaron-z-chiu/SegPilot"
              target="_blank"
              rel="noopener noreferrer"
            >
              github.com/aaron-z-chiu/SegPilot
            </a>
          </p>
        </div>
      </div>
    </footer>
  )
}
