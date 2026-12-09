# Canonical evidence: PERF-01 adaptive grouped tile

Canonical evidence is the pair of files under `logs/` for each case:

- `t16-auto-memcheck.log` / `.json`
- `t1024-auto-memcheck.log` / `.json`
- `t1024-uniform64-memcheck.log` / `.json`
- `t1024-hot8-memcheck.log` / `.json`
- `t16-auto-benchmark.log` / `.json`
- `t1024-auto-benchmark.log` / `.json`
- `t1024-uniform64-benchmark.log` / `.json`
- `t1024-hot8-benchmark.log` / `.json`
- `eight-case-pytest.log`
- `eight-case-pytest-initial.log` (historical initial assertion failure)
- `binary-hashes.txt` and `SHA256SUMS`

The T16 benchmark log is a reconstructed execution summary; its JSON is
authoritative. The filename `t1024-auto` means uniform256 (`route_case=auto`).
Everything under `logs/verification/` is exploratory and non-canonical.

Locked binary identities used for the canonical runs:

- probe SHA256 `9344071a974b68f23f294c19342b0ed0507407f7b5305b818b227af6259a4f8c`
- native library SHA256 `ab43b223261c6673c7c70c201d5084193e65e9d76771fb89b8d4f5e7757725fa`
- probe source SHA256 `98014a0d621c211de452eb2d1eaf04a1d7ec3095cc1ce5df7e02b7d2998c90f4`

The adaptive selector is opt-in through the probe. Default production tile
selection remains unchanged.
