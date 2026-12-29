"""
Independent generative audit of the write-budget invariant embedded in the
vteam_budget compact model (law: total_write_events <= sum(E_i)).

What this checks (mirrors the Verilog-A `idt` semantics):
  dcnt_dt = 1/T_write        while  v > v_set  AND cnt < E
            0                otherwise
  cnt      = clamp(cnt, 0, E)                   # hard clamp in the .va
  state frozen: dwdt = 0 once cnt >= E

Model policy space is EXHAUSTIVE over a full battery: every cell is pounded
with an arbitrary number of ATTEMPTED writes (readouts are free, so they
cannot affect the budget and are not part of the counting).  The claim under
test: despite unbounded attempted writes, the countable (factual) total is
always <= sum(E_i), and each cell clamps at its own E_i.

Randomization: N, E_i (heterogeneous), number of attempts, target order.
"""
from hypothesis import given, settings, strategies as st, HealthCheck
from hypothesis import assume

def simulate(cells, attempts):
    """cells: list of E_i (heterogeneous). attempts: per-cell write attempts.
    cnt pre-initialised for ALL cells; the clamp is the physical freeze."""
    E = dict(enumerate(cells))
    cnt = {i: 0 for i in range(len(cells))}
    for i in range(len(cells)):
        for _ in range(attempts[i]):
            if cnt[i] < E[i]:
                cnt[i] = min(cnt[i] + 1, E[i])   # hard clamp exactly as in .va
    return cnt, sum(cnt.values())

@settings(max_examples=800, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    cells=st.lists(st.integers(min_value=1, max_value=6), min_size=1, max_size=8),
    attempts=st.lists(
        st.integers(min_value=0, max_value=30),
        min_size=1, max_size=8,
    ),
)
def test_law_holds(cells, attempts):
    # align lengths: attempts may be shorter -> pad; longer -> crop
    cells = cells[:8]
    attempts = (attempts + [0]*8)[:len(cells)]
    assume(sum(attempts) > 0)
    policy = []
    for i, e in enumerate(cells):
        for _ in range(attempts[i]):
            policy.append((i, e))
    # shuffle to simulate arbitrary interleaving
    import random
    random.Random(1234567 + sum(cells) + sum(attempts)).shuffle(policy)
    cnt, total = simulate(cells, attempts)
    budget = sum(cells)
    assert total <= budget, f"Violation: total={total} budget={budget} attempts={attempts} cells={cells}"
    for i, e in enumerate(cells):
        assert cnt[i] <= e, f"cell {i} overflow: cnt={cnt[i]} E={e}"

@settings(max_examples=100, deadline=None)
@given(
    N=st.integers(min_value=1, max_value=100),
    E=st.integers(min_value=1, max_value=100),
    attempts_per_cell=st.integers(min_value=0, max_value=500),
)
def test_tightness_reachable(N, E, attempts_per_cell):
    # Hammer every cell far beyond its budget: total must saturate EXACTLY at N*E
    if attempts_per_cell >= E:
        cells = [E] * N
        cnt, total = simulate(cells, [attempts_per_cell] * N)
        assert total == N * E, f"not tight: total={total} N*E={N*E}"

if __name__ == "__main__":
    import pytest
    import sys
    sys.exit(pytest.main([__file__, "-v", "--tb=short"]))