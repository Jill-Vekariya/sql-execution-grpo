# GRPO follow-up runs

The completed Phase 5 and first Phase 6 runs are the reference. The
follow-up runs use the original TRAIN and VAL manifests, the verified SFT
adapter, and the Phase 5 model revision, precision, generation settings,
checkpoint steps and validation procedure.

| Trial | Change from Phase 5 |
| --- | --- |
| without-valid-and-length | Remove the validity bonus and output-length penalty from the reward total. Retain the output limit, timeout penalty, format term and hardened execution credit. |
| lower-kl | Change the KL coefficient from 0.04 to 0.02. Keep the rollout group at four. |
| seed-43 | Set the training and data seed to 43. |
| seed-44 | Set the training and data seed to 44. |

The two ablations use seed 42 and verify the accepted cohort and every
optimizer-step question ID against the published Phase 5 training receipt.
The additional seeds use the same eligibility rules and sampling procedure
with a different seed. Their candidate order and rollout draws can differ.

Training and validation are separate stages. Validation checks both
checkpoint adapters before generating on the frozen 2,304-question VAL
split. The earlier step wins ties on execution-correct count. Compare the
same question IDs against Phase 5 at matched steps and at the selected
checkpoint. Report measured GPU-hours, cash cost and the provider.

On 9 December 2026, Kaggle showed 51 minutes of GPU quota. The Colab
account showed zero compute units and connected to a free T4. Colab
displayed an estimated runtime of up to 4 hours 30 minutes. This estimate
can change. Use a verified free allocation for each stage.

The final test set stays sealed until Phase 9.
