# PPO-wp on the OM-X, trained until it learns

Two waypoints per episode (the paper's PPO-wp), rlwp's environments, controller and waypoint bounds.
Original hyperparameters. Stop rule: every 500 episodes the policy mean is evaluated on 50 episodes;
a run stops at 50% or after 20000 episodes. Budget / final evaluations: 100 episodes, seed 1000+s.
Queue: omp_tools/run_baselines_queue.sh, code 008805f. Updated 2026-12-11 00:07:27.

| task | rlwp: episodes, eval success | PPO-wp run | episodes trained | eval at rlwp's budget | learned (eval >= 50%) at episode | best periodic eval (episode) | last periodic eval | final eval, 100 episodes |
|---|---|---|---|---|---|---|---|---|
| Lift | 399, 94% | ppowp_long_lift_s0 | 12000 | - | **12000** | 52% (12000) | 52% | 56%, reward 56.2 |
|  |  | ppowp_long_lift_s1 | 2000 | - | **2000** | 80% (2000) | 80% | 83%, reward 61.5 |
|  |  | ppowp_long_lift_s2 | 2000 | - | **2000** | 100% (2000) | 100% | 100%, reward 67.8 |
| Stack (rel env) | 799, 100% | ppowp_long_stack_s0 | 20000 | - | no | 42% (15500) | 0% | 0%, reward 47.4 |
|  |  | ppowp_long_stack_s1 | 20000 | - | no | 24% (19500) | 20% | 21%, reward 53.7 |
|  |  | ppowp_long_stack_s2 | 20000 | - | no | 0% (500) | 0% | 0%, reward 44.7 |
| NutAssembly | 699, 88% | ppowp_long_nut_s0 | 213 | - | not yet | - | - | - |
|  |  | ppowp_long_nut_s1 | 154 | - | not yet | - | - | - |

