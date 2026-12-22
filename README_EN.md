# TSP: Temporal Semantic Pruning

This research package contains method TSP.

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

The CACH head and foundation runtime retain their original attribution. No blanket open-source license is assigned by this packaging operation; see `THIRD_PARTY_NOTICES.md` and `docs/RELEASE.md` before redistributing third-party assets.
