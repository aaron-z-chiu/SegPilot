export function FooterSection() {
  return (
    <footer className="site-footer">
      <div className="footer-grid">
        <div className="footer-col">
          <p className="footer-heading">License &amp; Attribution</p>
          <p>
            The source code is licensed under the{' '}
            <a
              href="https://github.com/aaron-z-chiu/SegPilot/blob/main/LICENSE"
              target="_blank"
              rel="noopener noreferrer"
            >
              Apache License 2.0
            </a>
            .
          </p>
          <p>
            Experiments use the{' '}
            <a
              href="https://www.robots.ox.ac.uk/~vgg/data/pets/"
              target="_blank"
              rel="noopener noreferrer"
            >
              Oxford-IIIT Pet Dataset
            </a>{' '}
            (Parkhi et al., CVPR 2012). Demonstration images are sourced from public-domain or CC0
            materials.
          </p>
        </div>

        <div className="footer-col">
          <p className="footer-heading">Privacy</p>
          <p>
            All image processing and model inference run locally in your browser. Uploaded images
            never leave your device. Cloudflare may collect traffic and performance metrics for
            website analytics.
          </p>
        </div>
      </div>
    </footer>
  )
}
