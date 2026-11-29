# Third-party notices and asset boundaries

This repository consolidates author-maintained agent and Attr-Corr adapters. It does not
bundle upstream vendor source trees, pretrained or fine-tuned weights, patient data, or
embeddings. Its own project-wide code license remains for the authors to choose. Do not
interpret this notice as permission to redistribute a third-party asset.

| Resource | Original project / access |
|---|---|
| PanEcho | https://github.com/CarDS-Yale/PanEcho ; https://github.com/CarDS-Yale/PanEcho/blob/main/LICENSES.md |
| EchoPrime | https://github.com/echonet/EchoPrime ; retain its source and checkpoint license notices |
| EchoNet-Dynamic | https://github.com/echonet/dynamic ; dataset access through the original project |
| EchoNet-LVH | https://github.com/echonet/lvh ; dataset access through the original project |
| MIMIC-IV-Echo | PhysioNet MIMIC-IV-Echo; credentialed access and applicable data use agreement |
| MIMICEchoQA | PhysioNet MIMIC-IV-Ext-EchoQA; original access and benchmark terms |
| Qwen3 / Qwen3-VL | Original Qwen model cards and licenses |
| MedGemma / LLaVA-Video | Original model cards, access requirements, and licenses |
| BiomedBERT, torchvision backbones | Original model cards and library licenses |
| LLaMA-Factory | https://github.com/hiyouga/LLaMA-Factory |

PanEcho's upstream notice distinguishes code and weights; its released model weights have
noncommercial/share-alike conditions. Check the pinned upstream notice for the asset used.
Each upstream asset remains subject to its own terms, regardless of the eventual EchoMERIT
code license.

`sonoharness.models` and `verge.tools` retain native preprocessing adapters migrated from
the research implementation. They depend on externally installed pinned vendor trees.
See `docs/SOURCE_MANIFEST.json` for file-level provenance and `docs/SETUP.md` for source
versions. Native BGR/channel layout, clip sampling, section mapping and aggregation are
intentionally preserved, including documented transfer limitations.
