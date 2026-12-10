# SAC (vanilla) on the OM-X, trained until it learns

Low-level actions every step (100 steps per episode), rlwp's environments.
Original hyperparameters. Stop rule: every 500 episodes the policy mean is evaluated on 50 episodes;
a run stops at 50% or after 20000 episodes. Budget / final evaluations: 100 episodes, seed 1000+s.
Queue: omp_tools/run_baselines_queue.sh, code 008805f. Updated 2026-12-11 00:07:26.

| task | rlwp: episodes, eval success | SAC (vanilla) run | episodes trained | eval at rlwp's budget | learned (eval >= 50%) at episode | best periodic eval (episode) | last periodic eval | final eval, 100 episodes |
|---|---|---|---|---|---|---|---|---|
| Lift | 399, 94% | sac_long_lift_s0 | 8500 | 0% | **8500** | 82% (8500) | 82% | 81%, reward 71.6 |
|  |  | sac_long_lift_s1 | 20000 | 0% | no | 0% (500) | 0% | 0%, reward 20.7 |
|  |  | sac_long_lift_s2 | 20000 | 0% | no | 0% (500) | 0% | 0%, reward 20.7 |
| Stack (rel env) | 799, 100% | sac_long_stack_s0 | 11415 | 0% | no, stopped early at 11415 | 0% (500) | 0% | 0%, reward 2.9 |
|  |  | sac_long_stack_s1 | 11402 | 0% | no, stopped early at 11402 | 0% (500) | 0% | 0%, reward 2.8 |
|  |  | sac_long_stack_s2 | 11321 | 0% | no, stopped early at 11321 | 2% (8000) | 0% | 2%, reward 46.7 |
| NutAssembly | 699, 88% | sac_long_nut_s0 | 11500 | 0% | **11500** | 54% (11500) | 54% | 55%, reward 728.4 |
|  |  | sac_long_nut_s1 | 12359 | 0% | not yet | 0% (500) | 0% | - |
|  |  | sac_long_nut_s2 | 10376 | 0% | not yet | 18% (9500) | 18% | - |
| PickPlace (can) | 999, 49% | sac_long_pickplace_s0 | 7000 | 0% | **7000** | 60% (7000) | 60% | 78%, reward 329.6 |
|  |  | sac_long_pickplace_s1 | 6000 | 0% | **6000** | 68% (6000) | 68% | 63%, reward 182.0 |
|  |  | sac_long_pickplace_s2 | 7500 | 0% | **7500** | 52% (7500) | 52% | 44%, reward 157.8 |
| Door | 599, 100% | sac_long_door_s0 | 1000 | 1% | **1000** | 100% (1000) | 100% | 100%, reward 46.1 |
|  |  | sac_long_door_s1 | 8618 | 0% | not yet | 0% (500) | 0% | - |
|  |  | sac_long_door_s2 | 8667 | 0% | not yet | 0% (500) | 0% | - |

