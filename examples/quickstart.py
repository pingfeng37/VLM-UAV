"""Run with python -m examples.quickstart from the repository root."""
from reliable_vlm import CostModel, Facts, FondPlanner, Profile, State
from reliable_vlm.deployment import plan_activation
from reliable_vlm.model import Domain, EXECUTE_LOCAL, NODE_FAIL


def main():
    profile = Profile("demo", 2, 100, 0, 0.2, 1, True)
    profiles = {profile.name: profile}
    nodes = ("u1", "u2")
    pairs = frozenset((d, profile.name) for d in nodes)
    facts = Facts(nodes, pairs, pairs, bs_busy=True)
    state = State(profile.name, code_loaded=frozenset({"u1"}))
    cost = CostModel(default_link_mbps=40)
    policy = FondPlanner(profiles, cost, K=1).synthesize(facts, state)
    action = policy.lookup(state, 0)
    print("Verified:", policy.report.covered)
    print("Initial action:", action)
    if action.kind == EXECUTE_LOCAL:
        failed = Domain(profiles, facts).apply(state, action, NODE_FAIL)
        print("After node loss:", policy.lookup(failed, 1))
    activation = plan_activation(profile, weights_loaded=True, code_loaded=False,
                                 link_mbps=cost.link("u2"), startup_s=cost.stages.cold_start_s)
    print("Standby transfer (MB):", activation.transfer_mb)


if __name__ == "__main__":
    main()
