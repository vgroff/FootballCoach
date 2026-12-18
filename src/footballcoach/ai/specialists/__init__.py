"""Kick specialists (agent_plans/kick_specialists_plan.md): shooter, passer and
wildcard networks trained by one-decision PPO episodes on states the frozen
main network reaches, plus their scoreboard. Opt-in: nothing here runs unless
scripts/train_specialists.py is launched."""

# "main_kick": the frozen main network forced to kick at the takeover with its
# own kick heads (the counterfactual baseline for kick quality); "main": the
# main network left alone (it may kick, pass or dribble on).
ARMS: tuple[str, ...] = ("shooter", "passer", "wildcard", "main_kick", "main")
SPECIALISTS: tuple[str, ...] = ("shooter", "passer", "wildcard")
# Arms whose action includes the teammate's run.
RUN_ARMS: frozenset = frozenset({"passer", "wildcard"})
