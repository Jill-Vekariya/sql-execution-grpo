## Verified extracted step-20 Kaggle continuation — 5 December 2026

The owner approved using the step-20 fallback and attaching the existing private
Kaggle dataset `jillvekariya/sqlrl-phase-3-step-20-recovery`. The original outer
ZIP in Windows Downloads independently matched
`ec1a40143f116169ebb4e375b39551224c556bf3199aaaa36eb0422697640cf4`.
The extracted recovery passed the original manifest checks and restored all
19 checkpoint members, both processed input files, and the unchanged source.
The trainer state is global_step=20, max_steps=807. No CUDA training was run
during the local restore test. The repacked ZIP is not byte-identical to the
original archive; its contents are authenticated by the two original manifest
digests embedded in `scripts/restore_t4_extracted.py`.

The private notebook `notebooks/Phase03_Kaggle_SFT_Step20.ipynb` is generated
by `scripts/build_kaggle_step20.py`. Its source payload contains the pinned
25 Python source files, locked requirements, required validation/audit metadata
and restore/evaluation wrappers. It excludes final-test plan and data,
credentials and model weights. The embedded source hashes match the recovery
environment receipt. The notebook does not need a private GitHub token.

The initial notebook mounts the approved recovery dataset, verifies the original
manifests and complete step-20 trainer state, installs the locked CUDA environment,
exposes only one Tesla T4 and resumes the original schedule. Its timed training
segment is eight hours. Completed notebook output must remain private; the
output manifest authenticates persisted files for later sessions. If a session
pauses, attach the verified private output and point PRIOR_OUTPUT to its
sqlrl_phase3 folder before continuing. Do not restart from step 20 when a newer
verified private checkpoint exists.

After step 807, the notebook checks the full final adapter and all 31 original
TRAIN-origin VAL SQLite hashes, generates all 2,304 predictions, executes and
scores them, replays the saved metric calculation and records measured trainer
and generation GPU hours separately. Historical discarded attempts have a
documented lower bound; provider quota usage is not inferred from trainer time.
The full run is not yet verified. The original Windows repo's dirty worktree
was preserved. Only source and verification evidence are committed; recovery
weights, generated local state and credentials are not published.

Launch via the official Kaggle CLI only after owner OAuth completes:
`powershell -File scripts/launch_kaggle_step20.ps1`.
It first confirms private notebook identity and saves the existing notebook and
metadata locally, then requests a private T4 run with the recovery dataset
attached. Kaggle CLI authentication is currently pending. The notebook has not
been updated or launched on Kaggle. No GRPO or final-test work is authorized.
