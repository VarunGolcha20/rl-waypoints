# PPO (vanilla) on the OM-X, trained until it learns

Low-level actions every step (100 steps per episode), rlwp's environments.
Original hyperparameters. Stop rule: every 500 episodes the policy mean is evaluated on 50 episodes;
a run stops at 50% or after 20000 episodes. Budget / final evaluations: 100 episodes, seed 1000+s.
Queue: omp_tools/run_baselines_queue.sh, code 008805f. Updated 2026-12-10 23:55:11.

| task | rlwp: episodes, eval success | PPO (vanilla) run | episodes trained | eval at rlwp's budget | learned (eval >= 50%) at episode | best periodic eval (episode) | last periodic eval | final eval, 100 episodes |
|---|---|---|---|---|---|---|---|---|
| Lift | 399, 94% | ppo_long_lift_s0 | 20000 | 0% | no | 32% (17000) | 0% | 0%, reward 42.7 |
|  |  | ppo_long_lift_s1 | 20000 | 0% | no | 4% (14500) | 0% | 0%, reward 32.7 |
|  |  | ppo_long_lift_s2 | 9500 | 0% | **9500** | 52% (9500) | 52% | 60%, reward 60.3 |
| Stack (rel env) | 799, 100% | ppo_long_stack_s0 | 18284 | 0% | no, stopped early at 18284 | 0% (500) | 0% | 0%, reward 14.4 |
|  |  | ppo_long_stack_s1 | 17557 | 0% | no, stopped early at 17557 | 0% (500) | 0% | 0%, reward 14.8 |
|  |  | ppo_long_stack_s2 | 17200 | 0% | no, stopped early at 17200 | 0% (500) | 0% | 0%, reward 16.4 |
| NutAssembly | 699, 88% | ppo_long_nut_s0 | 9492 | 0% | not yet | 0% (500) | 0% | - |
|  |  | ppo_long_nut_s1 | 10415 | 0% | not yet | 0% (500) | 0% | - |
|  |  | ppo_long_nut_s2 | 10109 | 0% | not yet | 0% (500) | 0% | - |
| PickPlace (can) | 999, 49% | ppo_long_pickplace_s0 | 10093 | 0% | not yet | 0% (500) | 0% | - |
|  |  | ppo_long_pickplace_s1 | 10305 | 0% | not yet | 0% (500) | 0% | - |
|  |  | ppo_long_pickplace_s2 | 9499 | 0% | not yet | 0% (500) | 0% | - |
| Door | 599, 100% | ppo_long_door_s0 | 4014 | 0% | not yet | 0% (500) | 0% | - |
|  |  | ppo_long_door_s1 | 2435 | 0% | not yet | 0% (500) | 0% | - |
|  |  | ppo_long_door_s2 | 2337 | 0% | not yet | 0% (500) | 0% | - |

