# Canonical trRosetta cohort IDs

`trrosetta_15051_ids.txt` is the ordered stable-ID manifest for the public
trRosetta training cohort. It is generated from the header tokens in the sole
`15051.fasta` member of the official sequence archive; IDs are not inferred
from numeric ranges or reconstructed from PDB naming conventions.

- Source URL: `https://yanglab.qd.sdu.edu.cn/trRosetta/benchmark/15051.tar.bz2`
- Source byte size: `2,093,125`
- Source archive SHA-256: `cc3812105a164219916a1caf326366fb9be7716b972ec1f0d1bcdaa70d1ecdb0`
- Extracted `15051.fasta` SHA-256: `5bfe4f92875b3fcb41d33f19fb094c6db10487fc15e582edd1fa8c9e7575ce38`
- Generated manifest SHA-256: `d2d1272ded95f7d2cd80e7e9c2e87b4261caceec208a15c6ac21bdd5c0e12222`
- Unique ID count: `15,051`

Reproduce from a verified archive:

```bash
tar -xOf 15051.tar.bz2 15051.fasta \
  | awk '/^>/{id=$1; sub(/^>/,"",id); print id}' \
  > trrosetta_15051_ids.txt
```
