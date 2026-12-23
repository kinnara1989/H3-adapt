# Internal source archive (cleaned production snapshot)

This directory preserves the cleaned FastH3 source used for the production delivery:
- `optimizations/`: local DiT/attention/layout/QTrim Python sources (including historical experiments for internal reference; only the files listed in the patch are used by production).
- `v4_overlay/`: V4 non-DiT overlay files.
- `vllm_omni_files/`: the 23 changed/added files in the final patched target tree relative to the base vllm-omni commit.
- `scripts/`: cleaned launch/run scripts and the 4-card regression matrix script.
- `qtrim/`: QTrim prebuilt libraries and kernel source.
- `CLEANUP_CHECKLIST.md`: cleanup decisions and validation notes.

For new-environment deployment use `../patches/0001_h3_prod.patch` plus `../operators/qtrim/*.so`; this `source/` tree is for internal traceability/rebuild reference.
