# PCP O-projection validation evidence

This branch holds evidence for an AI-assisted experimental vLLM Draft PR.
It is separate from the product branch and is not a runnable vLLM checkout.

- [Readable results and limitations](REPORT.md)
- [Commands, model provenance, and reproduction boundaries](REPRODUCE.md)
- [Existing upstream work overlapping historical patch 04](sources/patch04-existing-work-review.md)
- [Complete evidence archive](pcp-o-proj-v3-evidence.tar.gz)
- [Archive checksum](SHA256SUMS)
- [Product commit](https://github.com/leoxlhan/vllm/commit/491003c7db0f40aca31ebe127a776bb9030708bf)

The archive preserves all ten selected attempts: eight completed serving arms,
one PCP4-A2A quality-gate failure, and one operator-aborted PCP4-AGRS startup.
It includes every raw accuracy response, benchmark repetition, failure,
native FP8 comparison, measured source patch, recorded command, and export
manifest. Native FP8 failures and serving regressions remain failures and
regressions. These results do not establish readiness to merge.

The historical GPU matrix used upstream `d4d5313884d22fa94973c61919dcda97b8a75084`
with the same prerequisite patches for controls and candidates. The product
commit is based on newer main `8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1`;
its pre-commit and CPU tests passed (37 passed, 6 deselected in 29.63s),
but no new-main full-model GPU run is claimed.

Download the archive and checksum into the same directory, then verify and
extract them:

```bash
sha256sum -c SHA256SUMS
tar -xzf pcp-o-proj-v3-evidence.tar.gz
```

Use the extracted `README.md` and `REPRODUCE.md` to navigate the full package.
Paths mentioned in `REPORT.md` refer to that extracted package. Its
`verify_public.py` performs offline consistency checks without a model, GPU,
service, or HTTP request. The public export removes private infrastructure
identifiers and records original/exported hashes and transformations.

AI assistance was used to prepare the implementation, measurements, analysis,
and evidence. Human review and accountability remain the submitter's
responsibility.
