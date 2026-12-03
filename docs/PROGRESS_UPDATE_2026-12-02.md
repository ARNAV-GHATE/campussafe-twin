# Progress update: Week 6 check-in (December 2, 2026)

**To:** Prof. Gleb Tcheslavski · **Guidance:** Prof. Masud Rana · **From:** Arnav Ghate
**Check-in:** Wednesday, December 2, 2026 (presented December 3)
**Full tracker:** [progress/CampusSafe_Twin_Thesis_Weekly_Progress_Weeks_1_to_8.xlsx](progress/CampusSafe_Twin_Thesis_Weekly_Progress_Weeks_1_to_8.xlsx)

## Status by week

| Week | Check-in | Workstream | Status | Evidence |
|---|---|---|---|---|
| 1 | Oct 28 | Project foundation | Completed | commits `19a34df`–`14fe71e` on `main` |
| 2 | Nov 4 | Campus-scale scene (300 × 200) + emergency email | Reported, evidence to attach | screenshots / email logs pending |
| 3 | Nov 11 | NCM + World Models scope (Prof. Rana's email) | Completed | Requirements Matrix in tracker |
| 4 | Nov 18 | Task 1: NCM planner + Dreamer-style RSSM | Completed | `accf315`, [NCM_WORLD_MODEL.md](NCM_WORLD_MODEL.md) |
| 5 | Nov 25 | Task 2: hazard-aware navigation | In progress | `c2bded7`, [TASK2_NAVIGATION.md](TASK2_NAVIGATION.md) |
| 6 | **Dec 2** | **Cybersecurity testing** | **Completed (offline)** | [RESULTS.md](RESULTS.md), [results/nav/report.md](results/nav/report.md) |
| 7 | Dec 9 | Reliability benchmarking | In progress | – |
| 8 | Dec 16 | Project handoff | Planned | – |

## Week 6 (Nov 26 – Dec 2): cybersecurity testing

- 13 synthetic attacks across both tasks (7 on Task 1, 6 on Task 2) and four defense
  configurations (none, HMAC/sequence checks, world-model CUSUM monitor, both).
- 2,420 offline episodes: 1,300 for Task 1 and 1,120 for Task 2.
- Combined defense under the coordinated attack: Task 1 resilience R 0.86 vs 0.71 undefended;
  Task 2 route success 25 % vs 0 % (classical controller).
- Main finding: cryptographic checks and the world-model monitor cover each other's blind spots.

## Open issues

- Task 2 with the NCM + world-model planner completes 5 of 8 held-out routes (classical: 8 of 8).
- The world-model monitor raises false alarms in 75–88 % of clean runs when the NCM planner drives.
- Live Task 2 run in Gazebo, more learned-policy seeds and a fresh-environment test are pending.
- This work is on branch `ncm-world-model-cyber` (PR #2), not yet merged into `main`.

## Next (Weeks 7–8)

Retrain the world model on NCM rollouts and recalibrate; more doorway DAgger; LiDAR scan
matching for odometry recovery; repeat seeds; run Task 2 live in Gazebo on all 8 routes;
merge PR #2 and tag a release.

Results are as reported in the Dec 3 presentation and have not been independently rerun.
