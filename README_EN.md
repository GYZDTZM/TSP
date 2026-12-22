# TSP: Temporal Semantic Pruning

This research package contains only the final **V3J_both_context** system: DINOv3 spatial evidence, frozen NL1/ND2 binary experts, a three-round recurrent verifier with monotonic pruning and absorbing acceptance, and a context selection gate.

## Quick start

Use a CUDA-enabled PyTorch environment matching [the validated versions](environment/validated_versions.json). Install PyTorch and torchvision first.

```bash
git clone https://github.com/GYZDTZM/TSP.git
cd TSP
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python scripts/setup_external.py
```

**Weights are distributed separately.** The [manifest](weights/manifest.json) lists ten files. Obtain the five trained heads and the projection matrix from the authors. Acquire the DINOv2, DINOv3, SAM3 and RemoteCLIP backbones under their respective terms. Place the files in `weights/` using the names in the manifest. This repository includes no pretrained binaries.

```bash
python scripts/check_assets.py
python -m unittest discover -s tests -v
python scripts/infer.py --image-a T1.png --image-b T2.png --queries examples/queries.json --output outputs/example --save-evidence
```

Use your own registered image pair and a new output directory. The unit tests can also run before installing the weights. Two checkpoint-dependent checks will be skipped in that case.

Inputs are two aligned 512×512 RGB crops. Each query has `id`, `sam_words`, and `remote_words`; `auxiliary` is an explicit reference vocabulary. Queries produce independent masks rather than mutually exclusive semantic classes. A text interface alone does not establish reliable generalization to every unseen concept.

Outputs include per-query PNG masks and unpacked NPZ arrays for direct composition, recurrent stages, accepted responses, gate scores, and final masks. The recurrent stages are monotonic; the subsequent context gate can restore pixels from the direct branch.

To replay the saved evidence on CPU, run the following command.

```bash
python scripts/infer.py --evidence outputs/example/evidence.pt --queries examples/queries.json --device cpu --output outputs/replay
```

See the [evaluation protocol](docs/EVALUATION.md) and [training guide](docs/TRAINING.md) for the ground-truth format, verifier fine-tuning and gate training.

The archived full-test scores are SECOND query mIoU **40.5898%**, SC-SCD query mIoU **26.2248%**, LEVIR-CD F1 **89.8486%**, DSIFN F1 **68.1281%**, and WHU-CD F1 **87.6816%**. These all use the same final verifier and gate; they are not per-dataset historical maxima. See `results/` for counts and per-query scores.

The system uses source binary/semantic supervision and LEVIR/DSIFN binary supervision. It is not training-free. Release validation reproduced five cached samples exactly and one raw-image pair exactly against the original implementation; no full benchmark or training run was repeated during packaging.

The CACH head and foundation runtime retain their original attribution. No blanket open-source license is assigned by this packaging operation; see `THIRD_PARTY_NOTICES.md` and `docs/RELEASE.md` before redistributing third-party assets.
