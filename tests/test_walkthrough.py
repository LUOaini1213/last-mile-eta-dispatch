"""The small examples that can be worked out on paper."""
import numpy as np
import pytest

from lastmile import eta, policies, sim


def test_assignment_example():
    cost = {1: (10, 12, 20), 2: (11, 25, 22), 3: (30, 28, 15)}              # extra minutes of parcel p with courier A, B, C
    columns = [(k, (p,), float(cost[p][k])) for p in cost for k in range(3)]
    picked = policies.choose_groups(columns)
    assert sorted(columns[j][:2] for j in picked) == [(0, (2,)), (1, (1,)), (2, (3,))]
    assert sum(columns[j][2] for j in picked) == 12 + 11 + 15
    free, total = {0, 1, 2}, 0                                               # one parcel after the other, best courier still free
    for p in (1, 2, 3):
        k = min(free, key=lambda k: cost[p][k])
        free.remove(k)
        total += cost[p][k]
    assert total == 10 + 22 + 28


def test_insertion_example():
    w = sim.World(t=[0.0, 0.0, 0.0], x=[2.0, 4.0, 3.0], y=[0.0] * 3, station=(0.0, 0.0), couriers=1, promise=1000, per_km=3, load=0,
                  stop=[10.0] * 3, stop_guess=10)
    c = sim.Courier(0, w)
    c.loading_until = 1e-9                                                   # standing at the station with the parcels in hand
    assert sim.plan_cost(w, c, [0, 1], 0.0) == (16 + 32 + 32, {0: 16, 1: 32})
    assert [sim.plan_cost(w, c, q, 0.0)[0] for q in ([2, 0, 1], [0, 2, 1], [0, 1, 2])] == [147, 129, 138]
    assert sim.insert(w, c, [0, 1], 2, 0.0) == (129, [0, 2, 1])


def test_network_example():
    torch = pytest.importorskip("torch")
    net = torch.nn.Sequential(torch.nn.Linear(4, 2), torch.nn.ReLU(), torch.nn.Linear(2, 1))
    with torch.no_grad():
        net[0].weight[:] = torch.tensor([[1.0, 2, 1, 0], [-1, 0.5, 0, 1]])
        net[0].bias[:] = torch.tensor([0.0, 0.1])
        net[2].weight[:] = torch.tensor([[0.5, 1.0]])
        net[2].bias[:] = 0.4
    x = torch.tensor([[0.5, 1.0, 0.2, -0.4]])                                # parcels on hand, distance, two embedding numbers
    out = net(x)
    assert net[0](x)[0].tolist() == pytest.approx([2.7, -0.3], abs=1e-6)
    assert out.item() == pytest.approx(1.75)
    loss = torch.abs(2.05 - out).sum()
    loss.backward()
    assert loss.item() == pytest.approx(0.30) and net[2].bias.grad.item() == -1
    assert net[2].weight.grad[0].tolist() == pytest.approx([-2.7, 0.0], abs=1e-6)
    with torch.no_grad():
        for p in net[2].parameters():
            p -= 0.01 * p.grad
    assert net(x).item() == pytest.approx(0.527 * 2.7 + 0.41, abs=1e-5)


def test_quantile_example():
    waits = np.arange(10, 210, 10.0)                                         # 20 past deliveries: 10, 20, ..., 200 minutes
    band = lambda q: eta.pinball(waits, np.full(20, q), 0.9)
    assert min(waits, key=band) in (180, 190)                                # the 90% line: 18 of 20 are not later
