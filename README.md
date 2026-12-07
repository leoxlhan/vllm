# PCP idle-query repair: raw validation evidence

Product commit: `fda2a54efd6d1c35aa6b38ae4791245422cfa278`; parent: `8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1`.

- [Validation report and limits](evidence/README.md)
- [Reproduction commands](evidence/REPRODUCE.md)
- [Independent result review](evidence/final-independent-review.md)
- [Native contract analysis](evidence/native-contract-review.md)
- [Full evidence manifest](evidence/MANIFEST.json)
- [Download archive](pcp-idle-query-evidence.tar.gz) / [SHA256](pcp-idle-query-evidence.tar.gz.sha256)

The archive contains 104 files under `pcp-idle-query-evidence/`, including the failing baseline, its operator-induced termination, passing repair tests, fixed 128-question quality results, original common prerequisite patches and raw sanitized logs. It is 667,309 bytes compressed and 9,489,129 bytes of file content uncompressed.

Archive SHA256: `5deb418c485912506cba3192defb65fc454dc1effdad3256a42c90d241ac9e4a`. This evidence is separate from the two-file product change. No performance improvement or paired full-model accuracy equivalence is claimed.
