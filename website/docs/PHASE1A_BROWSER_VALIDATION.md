# Phase 1A Chromium validation

Measured in Chromium 159 on Windows using ONNX Runtime Web 1.31.1, WebAssembly SIMD and one thread. The six decoded fixtures include two Oxford-IIIT Pet photos and four synthetic inputs. Each model was checked against PyTorch CPU float32 on all six fixtures. The source-size mask result and timings use the 190×300 cat photo. Each ONNX weighs 7,895,103 bytes.

Session load includes the local download, SHA-256 verification and session creation. The first row includes runtime startup. Both inference columns include preprocessing and source-size mask projection. Results are from a single desktop run.

| Checkpoint | Session load (ms) | First image (ms) | Warm image (ms) | Max abs logit error | Max per-image mean abs error | Min model-grid agreement | Source mask agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `supervised_10_seed42_60ep` | 132.5 | 201.1 | 189.4 | 0.0007803440 | 0.00009180796 | 99.995422% | 99.994737% |
| `naive_10_seed42_60ep` | 27.1 | 193.5 | 191.8 | 0.001592696 | 0.0001932663 | 99.996948% | 100% |
| `threshold_10_seed42_60ep` | 27.1 | 191.9 | 192.8 | 0.001423746 | 0.0001559483 | 99.998474% | 99.998246% |
| `confidence_10_seed42_60ep` | 28.8 | 188.4 | 191.6 | 0.001588225 | 0.0001612017 | 99.998474% | 99.998246% |
| `supervised_5_seed42_60ep` | 30.5 | 190.2 | 195.3 | 0.0008631945 | 0.0001506562 | 99.998474% | 100% |
| `threshold_5_seed42_60ep` | 30.9 | 189.4 | 202.2 | 0.001304686 | 0.0001577152 | 99.998474% | 100% |
| `supervised_20_seed42_60ep` | 29.6 | 196.5 | 192.0 | 0.003983259 | 0.0002226213 | 99.996948% | 99.998246% |
| `threshold_20_seed42_60ep` | 25.8 | 194.1 | 200.4 | 0.001236916 | 0.0001117674 | 99.998474% | 100% |
| `confidence_tau06_10_seed42_60ep` | 27.4 | 193.1 | 194.0 | 0.002685070 | 0.0001859497 | 99.998474% | 100% |
| `confidence_band2_10_seed42_60ep` | 27.1 | 190.7 | 192.7 | 0.0004381537 | 0.00006767990 | 99.998474% | 100% |
| `supervised_band2_10_seed42_60ep` | 35.6 | 207.9 | 214.7 | 0.0003601313 | 0.00005257159 | 99.998474% | 100% |
| `supervised_10_seed43_60ep` | 26.3 | 200.7 | 204.9 | 0.002240211 | 0.0001736206 | 99.995422% | 100% |
| `confidence_10_seed43_60ep` | 27.4 | 200.3 | 214.4 | 0.001037836 | 0.00008730040 | 99.998474% | 99.998246% |
| `supervised_10_seed44_60ep` | 26.2 | 195.6 | 194.4 | 0.001384556 | 0.0001301446 | 99.996948% | 100% |
| `confidence_10_seed44_60ep` | 25.0 | 187.3 | 186.8 | 0.0003661849 | 0.00005773512 | 99.998474% | 99.998246% |
| `supervised_10_seed42` | 25.8 | 181.9 | 187.0 | 0.0003211200 | 0.00005521158 | 99.998474% | 100% |
