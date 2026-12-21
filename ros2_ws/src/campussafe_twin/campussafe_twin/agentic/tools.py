"""World Model + NCM as tools for the security agents (needs PyTorch and the trained models).

The agents use the same trained networks as the `ncm` policy, but keep their
own belief, so the security layer is independent of which policy drives the
robot (rule, slm, ncm):

  update(state)            world-model posterior update from the robot's knowledge
  local_action(state)      NCM greedy plan -> first action (safe-mode autonomy)
  intent(state, action)    is this command something the robot would plausibly do?
                             support  share of K sampled NCM plans that contain it
                             deficit  how much worse its imagined outcome is than the
                                      NCM plan's, in world-model imagination
                                      (relative; > 0 means worse)
"""
from __future__ import annotations

import numpy as np
import torch

from ..core.actions import Action
from ..core.validator import validate
from ..learning import MODEL_DIR
from ..learning.ncm_policy import NCMPolicy, state_condition


class SharedModels:
    """Loads the networks once per process."""

    def __init__(self, model_dir: str | None = None):
        self.p = NCMPolicy(model_dir or MODEL_DIR, select=False)


class AgentTools:
    K = 16                 # sampled plans for the intent check
    TEMPERATURE = 1.5      # broad sampling: we want the planner's whole plausible set, not its best guess
    TOP_K = 8

    def __init__(self, shared: SharedModels):
        p = shared.p
        self.L, self.b, self.wm, self.tok, self.gen = p.L, p.b, p.wm, p.tok, p.gen
        self.w_exp = p.w_exp
        self.belief = None
        self.prev_t = 0.0

    def reset(self, seed: int = 0) -> None:
        torch.manual_seed(50_000 + seed)
        self.belief = None
        self.prev_t = 0.0

    def update(self, state: dict) -> None:
        obs = self.L.state_obs(state)
        if self.belief is None:
            self.belief = self.wm.init_belief(obs)
        else:
            act = self.L.action_vec(state["robot_location"], state["guiding_to_exit"], self.prev_t)
            self.belief = self.wm.observe(self.belief, act, obs)
        self.prev_t = state["time_s"]

    def _cond(self, state):
        if self.belief is None:
            self.update(state)
        cond, _ = state_condition(self.L, state, self.wm, self.belief)
        return torch.as_tensor(cond)[None]

    @torch.no_grad()
    def greedy_plan(self, state: dict) -> np.ndarray:
        plans, _ = self.gen.generate(self._cond(state), self.tok, temperature=0, top_k=4)
        return plans.numpy()

    def local_action(self, state: dict) -> Action:
        a = self.L.token_to_action(int(self.greedy_plan(state)[0, 0]))
        if not validate(a, state, self.b)[0]:
            from ..core.policies import RulePolicy
            a = RulePolicy._decide(state)
        return a

    @torch.no_grad()
    def intent(self, state: dict, action: Action) -> tuple[float, float]:
        cond = self._cond(state)
        plans, _ = self.gen.generate(cond.repeat(self.K, 1), self.tok, temperature=self.TEMPERATURE, top_k=self.TOP_K)
        toks = plans.numpy().ravel()
        tgt = self.L.action_to_token(action)
        support = float(np.mean(toks == tgt))
        g = self.greedy_plan(state)
        c = g.copy()
        c[0, 0] = tgt
        s = NCMPolicy.score(self, state, np.concatenate([g, c]))   # duck-typed: uses L, b, wm, belief, w_exp
        deficit = float((s[0] - s[1]) / (abs(s[0]) + 1.0)) if s[1] > -1e8 else float("inf")
        return support, deficit
