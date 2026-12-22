# Attribution and licensing boundaries

TSP adds a query-separable recurrent verifier, absorbing acceptance, context arbitration, and the integration of frozen evidence sources. The implementation retains the following upstream dependencies and their original notices:

- **Seg2Change**: CACH (`CHead_FPN_FDR`), feature fusion/decoder blocks, and the integrated vision runtime. Pinned repository and commit are in `external/manifest.json`. The CACH architecture is attributed to Seg2Change; its name and provenance are not concealed.
- **DINOv2 / DINOv3**: pretrained visual backbone weights and the corresponding runtime. The DINOv2 source carries Meta's Apache-2.0 notice. DINOv3 weights remain subject to their own distribution terms.
- **SAM3**: pretrained model and source with Meta's original notices; local Windows compatibility changes are represented as an explicit patch.
- **RemoteCLIP** and the upstream **OpenCLIP/ClearCLIP** implementation: pretrained vision-language evidence and dense feature interfaces.
- **timm**, PyTorch, NumPy, Pillow and other environment dependencies retain their respective licenses.

The checked-out Seg2Change revision does not supply a repository-level license file in this workspace. This package does not infer or grant a license for that upstream repository. Third-party source copies and all weights are excluded from ordinary Git tracking; the public code package provides the pinned dependency reference, provenance and runtime patch.

No blanket MIT/Apache or other open-source license has been assigned to the author's TSP code by this packaging operation. The rights holder should choose the intended code/weight distribution terms when publishing. Publication metadata and author identities have not been invented.
