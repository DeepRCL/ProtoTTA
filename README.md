<div align="center">

# ProtoTTA

### Explainable Test-Time Adaptation via Prototype Guidance

**ICLR 2027**

[![arXiv](https://img.shields.io/badge/arXiv-2604.15494-b31b1b.svg)](https://arxiv.org/abs/2604.15494)
[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-2563eb.svg?style=flat-square)](https://openreview.net/forum?id=7SjXsz9A80)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)

Mohammad Mahdi Abootorabi<sup>1,2</sup>, Parvin Mousavi<sup>2,3</sup>, Purang Abolmaesumi<sup>1</sup>, Evan Shelhamer<sup>1,2</sup>

<sup>1</sup>University of British Columbia &nbsp; <sup>2</sup>Vector Institute &nbsp; <sup>3</sup>Queen's University

[Main message](#main-message) · [Use ProtoTTA](#use-prototta-on-your-prototype-network) · [Reproduce the paper](#reproduce-the-paper) · [Metrics](#measuring-and-explaining-adaptation) · [Citation](#citation)

</div>

<p align="center">
  <img src="assets/prototta_pipeline.png" width="100%" alt="ProtoTTA pipeline: prototype similarities and output logits of reliable test samples define two entropy losses, mixed by a label-free estimate of prototype reliability.">
</p>

Prototype networks explain predictions by matching inputs to learned prototypes, but they break under
distribution shift. **ProtoTTA** adapts them at test time without labels: it minimizes the binary
entropy of the predicted-class prototype activations (an importance-weighted cross-entropy for
prototypes shared across classes), mixes this objective with output entropy using a label-free estimate
of prototype reliability, and updates normalization and structural parameters on reliable samples only.
Because the model reasons through prototypes, we can also measure and explain how adaptation changes
that reasoning. This is the official code of the ICLR 2027 paper, covering
ProtoViT, ProtoPNet, ProtoPFormer, and ProtoLens.

## Main message

**Interpretable prototypes can both guide test-time adaptation and show how adaptation changes the
evidence behind a prediction.**

- **Robustness.** ProtoTTA is the most accurate method on all four backbones (Table 1). On
  ProtoViT/CUB-200-C it reaches 60.1%, compared with 51.9% unadapted and 59.0% for EATA, the strongest
  baseline.
- **Right evidence, not only right answers.** ProtoTTA has the highest prototype alignment (PCA-W) and
  prediction stability on all four backbones (Table 2). On CUB's annotated bird parts, its prototypes
  stay on the same parts as on the clean photo more often than EATA's (Table 4).
- **What drives the gain.** The prototype objective and the reliability filter both add accuracy, and
  the label-free controller avoids poor choices of λ without a per-backbone sweep (Table 3). The
  controller costs extra gradient computations; on ProtoViT, a fixed λ or a calibrate-once mode removes
  most of this cost (Appendix N).
- **Explainable adaptation.** A VLM reads prototype reasoning boards to score the model's reasoning and
  to describe in language how adaptation changed it.

## Use ProtoTTA on your prototype network

[`ProtoTTA/`](ProtoTTA) is a model-agnostic implementation that needs only PyTorch:

```python
import torch
from ProtoTTA import PrototypeBatch, ProtoTTAAdapter, ProtoTTAConfig, configure_model

# Adapt normalization parameters and attention biases; freeze everything else.
params, _ = configure_model(model, extra_parameter_patterns=("*attn*bias",))
optimizer = torch.optim.Adam(params, lr=1e-3)

adapted = ProtoTTAAdapter(
    model, optimizer,
    prototype_class_identity=model.prototype_class_identity,     # [P, C]
    classifier_weights=model.last_layer.weight.detach().clone(),  # [C, P]
    config=ProtoTTAConfig(),                                      # adaptive λ (Appendix L)
    output_extractor=lambda out: PrototypeBatch(logits=out[0], prototype_scores=out[2]),
)

for images, _ in test_loader:          # no labels are used
    logits = adapted(images)[0]        # predict, then take one adaptation step
```

[`ProtoTTA/ADDING_NEW_MODEL.md`](ProtoTTA/ADDING_NEW_MODEL.md) covers distance-based or shared
prototypes, sub-prototypes, the reliability filter, and the settings of each backbone in the paper.

## Reproduce the paper

```bash
git clone https://github.com/DeepRCL/ProtoTTA.git && cd ProtoTTA
conda env create -f protovit_env.yml       # adaptation and metrics
conda env create -f vlm_environment.yml    # VLM judges and narrators
```

Each folder's README describes the data and the source model and gives the exact command for every
table it covers:

| Folder | Results |
|---|---|
| [`ProtoViT/`](ProtoViT) | ProtoViT on CUB-200-C: Tables 1–3, 6, 8–11; Figures 2–3, 5–8 |
| [`ProtoPNetVLM/protopnet_tta/`](ProtoPNetVLM/protopnet_tta) | ProtoPNet on SICAPv2-C: Tables 1–3, 6, 8, 10 |
| [`ProtoPFormer/`](ProtoPFormer) | ProtoPFormer on Stanford Dogs-C: Tables 1–3, 6, 8, 10 |
| [`ProtoLens/`](ProtoLens) | ProtoLens on Amazon-C: Tables 1–3, 7, 8 |
| [`ProtoViT/explanation_eval/`](ProtoViT/explanation_eval) | Part annotations, human and VLM studies, narrator validation: Tables 4, 5, 9; Appendices E.3, O, P |
| [`experiments/`](experiments) | Controller ablation, hyperparameter re-selection, timing, calibrate-once: Tables 3, 12, 13 |

Notes:
- Adaptation never uses target labels. Labels were used to select hyperparameters by a grid search on a
  single corruption (Appendices L and M) and by the offline evaluation scripts.
- Source checkpoints are not included. The ProtoPNet folder contains the model code to load a
  checkpoint but not its training pipeline.
- The corruption generators (`create_cub_c.py`, `create_dogs_c.py`, `create_sicap_c.py`) are not
  seeded, so a regenerated benchmark has different random draws than ours and can give different
  results.
- `frost` blends uniform noise into the image when the ImageNet-C frost images are not found, as in our
  benchmarks (ProtoPFormer's generator always does).

## Measuring and explaining adaptation

Accuracy shows whether adaptation helps; these metrics show whether it restores the evidence behind each
prediction. Labels, clean photos, and part annotations are used only for offline evaluation, never for
adaptation.

| Metric | What it measures | Code |
|---|---|---|
| PCA-W | Share of the top-10 prototype evidence that supports the true class (needs no clean input) | each backbone's evaluator |
| PAC | Cosine similarity of prototype activations: adapted model on the corrupted input vs. unadapted model on the clean input | each backbone's evaluator |
| Prediction stability | Agreement of those two predictions | each backbone's evaluator |
| Part consistency, part stability | Whether prototypes cover the same annotated bird parts across a class's images, and on the corrupted and clean photo (CUB) | [`ProtoViT/explanation_eval/`](ProtoViT/explanation_eval) |
| VLM scores | 1–5 ratings of focus relevance, prototype match, and overall adaptation quality | [`ProtoViT/vlm_eval.py`](ProtoViT/vlm_eval.py) |

[`ProtoTTA/INTERPRETABILITY_METRICS.md`](ProtoTTA/INTERPRETABILITY_METRICS.md) gives the definitions
for use with a new model.

<p align="center">
  <img src="assets/explainable_tta.png" width="100%" alt="Reasoning boards of the unadapted and adapted model for a corrupted bird, and the VLM's comparison.">
</p>

Prototype reasoning boards show which regions and prototypes drive each prediction before and after
adaptation, and a VLM describes the change in language. The human study, the blinded VLM comparison,
and the validation of the VLM narrator are in [`ProtoViT/explanation_eval/`](ProtoViT/explanation_eval).

## Citation

```bibtex
@inproceedings{abootorabi2027prototta,
  title     = {ProtoTTA: Explainable Test-Time Adaptation via Prototype Guidance},
  author    = {Abootorabi, Mohammad Mahdi and Mousavi, Parvin and Abolmaesumi, Purang and Shelhamer, Evan},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Acknowledgements

The backbones build on [ProtoViT](ProtoViT/LICENSE) (MIT), [ProtoPFormer](ProtoPFormer/LICENSE)
(Apache 2.0), ProtoLens, and ProtoPNet; the baselines follow Tent, EATA, SAR, and MEMO; Amazon-C is
generated with WildNLP. Our code is released under the [MIT License](LICENSE). For questions, open an
issue or email the first author.
