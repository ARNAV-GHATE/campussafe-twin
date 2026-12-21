# Progress update: World Model + NCM in the agentic cybersecurity framework (December 21, 2026)

**To:** Prof. Masud Rana · **From:** Arnav Ghate
**Request:** implement the World Model and NCM within the agentic cybersecurity framework of the robotic twin model.

## What was delivered

- **Agentic cybersecurity framework** (`agentic/`, `defense=agentic`, offline and ROS 2): a team of security agents (Sentinel → Analyst → Responder → Recovery, coordinated over a shared blackboard with an audit log). The World Model and NCM are the agents' tools:
  - *World Model*: sensor plausibility monitor; imagines the outcome of every incoming command and compares it with the robot's own plan.
  - *NCM*: intent support for every command (does the planner ever produce it?); safe-mode autonomy that replaces suspicious commands with the robot's own NCM action.
- **Three new attacks on the AI agent itself:** `stolen_key` (validly signed forged commands), `prompt_injection` (instruction hidden in a signed BMS operator message), `agent_hijack` (both + fake exit fire).
- **Recovery actions the earlier defenses lacked:** session-key rotation from a keystore secret, rollback of the exact command identified as forged, withdrawal of false alarms once the robot confirms a hazard is real, trust re-admission on probation.
- **Incident reports** with ATT&CK for ICS / OWASP LLM technique ids, confidence, containment and escalation times.
- 3,320 new offline episodes; 8 new tests (32 total, all passing).

## Key results (vs. the existing `full` defense)

| | full | agentic |
|---|---|---|
| Stolen key, `ncm`: resilience R / forged commands executed per run | 0.76 / 18.7 | 0.89 / 1.2 |
| Prompt injection (worst-case injectable agent): R / injected actions | 0.89 / 2.4 | 0.97 / 0 |
| Agent hijack, `ncm`: R | 0.76 | 0.81 |
| Attack-free runs ending with a false alarm still standing (`ncm`) | 25 % | 0 % |
| Seven existing attacks | – | unchanged |

Details: [AGENTIC_CYBERSECURITY.md](AGENTIC_CYBERSECURITY.md), [results/agentic/report.md](results/agentic/report.md).

## Open questions

1. The term "agentic cybersecurity framework" was interpreted as (a) autonomous security agents defending the robot and (b) security of the robot's own AI agent. Is a specific framework or paper intended instead?
2. Should the framework also be applied to Task 2 (navigation)?
3. Prompt injection is measured with a worst-case stand-in, because Ollama is not available in the experiment environment. Which SLM should be used for a real-model run?

## Not yet done

- Live Gazebo run with `defense:=agentic` (the ROS 2 wiring is verified on the ROS stub).
- Hazard-suppression detection is still weak; a forecast-based test was tried and did not work (documented as a negative result).
