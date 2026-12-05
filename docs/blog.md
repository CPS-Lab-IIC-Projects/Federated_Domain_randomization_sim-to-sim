# What changed after training to 3 million steps

**Rajneesh Kumar, CPS Lab internship, 5 December 2026**

I compared three ways to train a simulated robot arm to pick up and place a cube. The fixed-physics model trained with one set of physics. The centralized model trained while cube mass, friction and gravity changed. The federated model used two clients with different cube-mass ranges; each client kept its own experience and shared policy updates.

All three models reached 3 million environment steps. I tested each one on the same nine physics settings, with 200 episodes per setting. Six settings used values outside the ranges seen during training.

## Results on unfamiliar physics settings

Across those six settings, fixed physics succeeded in 389 of 1,200 episodes (32.42%). Centralized randomization succeeded in 149 (12.42%), and federated training succeeded in 403 (33.58%). Compared with the saved 2 million step models, the rates changed by +2.17, −15.33 and +9.33 percentage points, in that order. On the usual physics setting, success was 37.5%, 14.0% and 37.0%.

![Success rates across the nine tested physics settings](code/figures/physics_settings.png)

The results differ by method. Fixed physics and federated training improved on the six unfamiliar settings. Centralized randomization scored lower. This comparison uses one training run per method, so it does not show whether the same pattern will happen again.

## Raised targets remain difficult

I grouped the 200 usual-physics episodes by target height. Fixed physics reached 52 of 55 table-level targets and 23 of 34 targets up to 5 cm high. Centralized randomization reached 21 of 55 and 7 of 34. Federated training reached 52 of 55 and 22 of 34. None of the methods reached any of the 111 targets more than 5 cm above the cube’s resting height.

![Success counts grouped by target height](code/figures/target_height.png)

The earlier federated breakdown (42/55 table targets and 14/34 raised targets) came from the 2 million step model. It did not match the 3 million step test, which had 74 successes in 200 episodes. The corrected 3 million step counts are 52/55 and 22/34. I will inspect whether the robot misses the cube, fails to lift it, or drops it while moving.

## What I can conclude

In this run, federated training had the highest average success across the six unfamiliar physics settings. The results do not show a general advantage yet: each method has one training seed, and federated training used one split of cube-mass ranges. More training runs with different random seeds and another client split are needed to see whether the results hold.
