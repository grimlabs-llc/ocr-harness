# Third-party notices

This repository and the MajoranaOCR-00 release build on the following
third-party artifacts. All are used per their respective licenses; this
project adds no upstream-licensed code changes to them beyond integration.

| Component | License | Role | Notice |
|---|---|---|---|
| [OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3) | Apache-2.0 | Lineage base model of MajoranaOCR-00 | Upstream Apache-2.0 notice accompanies the weights; MajoranaOCR-00 is a derivative and names the base. |
| Qwen3 / Qwen3.5 (Alibaba) | Apache-2.0 | Language-model lineage of the OvisOCR3 architecture family | — |
| [OmniDocBench](https://github.com/opendatalab/OmniDocBench) (v1.6) | Apache-2.0 | Evaluation benchmark + reference scorer (pinned revisions) | Benchmark pages are never used in training; used for evaluation only. |
| PaddleOCR-VL 1.6 / 1.8 (PaddlePaddle) | Apache-2.0 | Optional independent verifier models in the harness (formula/table tracks) | Runtime dependency, not part of the released weights. |
| PP-DocLayoutV4 (PaddlePaddle) | Apache-2.0 | Optional layout model for the alternate-base fallback | Runtime dependency. |
| PyTorch, vLLM, Transformers, PEFT, pandas, et al. | Apache-2.0 / BSD / MIT (see `requirements.lock`) | Runtime stack (host-inherited, recorded read-only) | — |

MajoranaOCR-00 and this repository are released under the Apache License
2.0 (© Grimlabs LLC); the Apache-2.0 notice of the lineage base OvisOCR3
accompanies the weights.
