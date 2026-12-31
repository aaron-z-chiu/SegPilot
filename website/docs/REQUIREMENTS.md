# Shared website requirements

**SegPilot: Confidence and Label Efficiency in Semi-Supervised Semantic Segmentation**

Zecheng Qiu, Qinruo Liu, and Zihan Qu. Macau University of Science and Technology. Computer Vision (CS460) course project.

## Visitor experience

- Lead with the interactive demo, followed by a concise project introduction, method overview, and selected experimental results. Show a GitHub button linking to <https://github.com/aaron-z-chiu/SegPilot>.
- Support one model or two models side by side on the same image. Default to Supervised and Confidence Weighting, both at 10% labels and seed 42. Distinguish method, label budget, seed, threshold, reweighting and historical horizon where relevant.
- Accept local image files and curated examples with documented permission. Show the image, predicted class mask and adjustable overlay. Display the class legend and show aligned ground truth when supplied. Support local PNG downloads.
- Support all 16 checkpoint entries. Enable real evaluation per model after export and browser validation. Show unavailable entries and actionable loading, cancellation and error states.
- Preserve the distinction between uncertain trimap pixels and geometric contour F1. Use stored experiment records for research results and identify the historical 20-epoch baseline separately.

## Visual direction for Antigravity

Use a restrained university research page with white or warm-white backgrounds, dark gray text, academic typography, subtle borders and controlled spacing. Use the existing orange, navy and yellow class colors. Keep the three class names visible alongside their colors. The demo takes precedence over the title block. Avoid neon, dark futuristic treatments, glass effects, promotional hero typography, decorative AI imagery and excessive cards. Use simple English, keyboard-operable controls, visible focus, responsive comparison panels and accessible status text.

## Privacy and publication

The site will be public by direct URL at `segpilot.zecqiu.com`. Serve both the robots meta tag and the HTTP `X-Robots-Tag: noindex, nofollow` header. Leave crawling available so compliant crawlers can read the directives. Noindex is a request to crawlers and offers no access control or guarantee of exclusion. The site needs no sitemap, indexing integration, application-level analytics or tracking scripts, advertising, third-party telemetry, authentication, database or paid API; Cloudflare may collect zone-level traffic and performance metrics at the domain edge.

Process uploaded images locally and keep their pixels and filenames out of network requests. Downloaded visualizations are generated locally. Public examples need provenance and permission before inclusion. Omit student IDs and the PDF report.

## Implementation and research boundary

Keep the shared TypeScript contract, development mock isolation, ONNX Runtime Web browser engine, academic frontend, and static hosting configuration cleanly separated under `website/`. Keep the original research implementation, PyTorch checkpoints, frozen evaluation results, and report files completely intact. Public production builds must always execute the real ONNX Runtime Web engine; simulated masks remain restricted to local development.
