# Public model source metadata

Checked at: `2026-12-05T04:12:29.851974+00:00`.

The public [PhalaCloud/GLM-5.3-W4AFP8](https://huggingface.co/PhalaCloud/GLM-5.3-W4AFP8) repository currently resolves to
`03179e95916f9f79a92536e76da63f9251d93d4f` (API last modified `2026-08-31T22:56:52.000Z`).
The public repository is neither private nor gated according to its API metadata.

The local checkpoint README names this repository. Its original download revision
was not recorded. The following comparisons use the immutable public revision:

| File | Bytes (local/public) | Local SHA256 | Public SHA256 | Exact match |
| --- | ---: | --- | --- | --- |
| `config.json` | 3937/3937 | `90a0ff12b621d25a7d25d33480d31cec550aeef1306345529cc28dfa88cbefa3` | `90a0ff12b621d25a7d25d33480d31cec550aeef1306345529cc28dfa88cbefa3` | True |
| `model.safetensors.index.json` | 16581915/16581915 | `bccdb3c49e80d150e75ec9a5994369a167f410b8f697f05e5b7d6dd2a50747b6` | `bccdb3c49e80d150e75ec9a5994369a167f410b8f697f05e5b7d6dd2a50747b6` | True |
| `README.md` | 3653/3653 | `82d59eeda7704db5402e432b79371a7fa4ce1c0321c5db4a8973d8171cf8d734` | `82d59eeda7704db5402e432b79371a7fa4ce1c0321c5db4a8973d8171cf8d734` | True |

Downloaded metadata also matches the API Git blob ID, or the LFS SHA256 for the
index. Canonical revision-pinned URLs and API object IDs are retained in the JSON.

The local index maps 176,997 tensor names to 41 weight shards. No tensor data or weight
shards were downloaded or hashed. Matching config/index/README cannot establish
full weight-byte identity or prove the original local download revision: multiple
revisions may share the same metadata.

For public reproduction, use the following model source and pin while retaining
the published server/topology/workload options:

- Model: `PhalaCloud/GLM-5.3-W4AFP8`
- Revision: `03179e95916f9f79a92536e76da63f9251d93d4f`
- vLLM source argument: `--revision 03179e95916f9f79a92536e76da63f9251d93d4f`

Metadata-only verification (does not download model weights):

```bash
hf download PhalaCloud/GLM-5.3-W4AFP8 \
  --revision 03179e95916f9f79a92536e76da63f9251d93d4f \
  --include config.json model.safetensors.index.json README.md \
  --local-dir ./glm53-public-metadata
sha256sum ./glm53-public-metadata/config.json \
  ./glm53-public-metadata/model.safetensors.index.json \
  ./glm53-public-metadata/README.md
```

This audit did not change test configuration, launch services, or use GPUs.
No credentials, request headers, process environments, or signed redirect URLs
are included. Local paths are represented by `<LOCAL_CHECKPOINT>`.
