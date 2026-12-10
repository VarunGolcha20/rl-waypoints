# rlwp vs the baselines on the OpenMANIPULATOR-X (simulation)

Same task config (environment, controller), same number of training episodes, 3 seeds each, evaluation over 100 episodes with seeds 1000-1002. rlwp: 20 optimiser restarts; baselines: the policy mean. PPO-wp also has rlwp's waypoint bounds; vanilla PPO / SAC act every step (100 steps), numbers from their long runs' checkpoint at this episode count. '-' = not trained yet.

| task | config | method | train episodes | eval success per seed | eval success (mean ± sd over seeds) | eval reward (mean ± sd over seeds) | train success, last 25 episodes |
|---|---|---|---|---|---|---|---|
| Lift | Lift_omx | rlwp (omx_lift_v2) | 399 | 99% / 100% / 83% | **94% ± 8%** | 67.18 ± 3.20 | 99% |
|  |  | PPO-wp | 399 | 0% / 0% / 0% | **0% ± 0%** | 35.35 ± 3.89 | 0% |
|  |  | PPO (vanilla) | 399 | 0% / 0% / 0% | **0% ± 0%** | 28.84 ± 2.20 | 0% |
|  |  | SAC (vanilla) | 399 | 0% / 0% / 0% | **0% ± 0%** | 13.53 ± 6.63 | 1% |
| Stack | Stack_omx_rel | rlwp (omx_stack_rel) | 799 | 100% / 99% / 100% | **100% ± 0%** | 116.85 ± 0.97 | 100% |
|  |  | PPO-wp | 799 | 0% / 0% / 0% | **0% ± 0%** | 17.22 ± 0.90 | 0% |
|  |  | PPO (vanilla) | 799 | 0% / 0% / 0% | **0% ± 0%** | 20.00 ± 1.72 | 0% |
|  |  | SAC (vanilla) | 799 | 0% / 0% / 0% | **0% ± 0%** | 6.81 ± 2.20 | 0% |
| NutAssembly | NutAssembly_omx | rlwp (omx_nut) | 699 | 78% / 96% / 91% | **88% ± 8%** | 521.60 ± 217.39 | 89% |
|  |  | PPO-wp | 699 | 0% / 0% / 0% | **0% ± 0%** | 26.67 ± 0.19 | 0% |
|  |  | PPO (vanilla) | 699 | 0% / 0% / 0% | **0% ± 0%** | 20.27 ± 11.62 | 0% |
|  |  | SAC (vanilla) | 699 | 0% / 0% / 0% | **0% ± 0%** | 7.56 ± 0.73 | 0% |
| PickPlace (can) | PickPlace_omx | rlwp (omx_pickplace) | 999 | 0% / 66% / 82% | **49% ± 35%** | 98.43 ± 46.14 | 41% |
|  |  | PPO-wp | 999 | 0% / 0% / 0% | **0% ± 0%** | 34.59 ± 0.52 | 0% |
|  |  | PPO (vanilla) | 999 | 0% / 0% / 0% | **0% ± 0%** | 24.04 ± 12.86 | 0% |
|  |  | SAC (vanilla) | 999 | 0% / 0% / 0% | **0% ± 0%** | 4.64 ± 2.91 | 0% |
| Door | Door_omx | rlwp (omx_door) | 599 | 100% / 100% / 100% | **100% ± 0%** | 60.06 ± 0.07 | 100% |
|  |  | PPO-wp | 599 | 0% / 0% / 0% | **0% ± 0%** | 22.69 ± 0.25 | 0% |
|  |  | PPO (vanilla) | 599 | 0% / 0% / 0% | **0% ± 0%** | 17.55 ± 2.92 | 0% |
|  |  | SAC (vanilla) | 599 | 1% / 0% / 0% | **0% ± 0%** | 13.42 ± 2.21 | 24% |
