import torch
import torch.nn.functional as F

from datp.training.losses import dr_loss, dr_pseudo_outcome, ips_bce_loss

PI = torch.tensor([0.7, 0.1, 0.1, 0.1])
P_CLICK = torch.tensor([0.2, 0.5, 0.3, 0.8])
LOGIT = torch.tensor([-1.0, 0.3, 0.1, 2.0])


def log(n, pi):
    g = torch.Generator().manual_seed(0)
    arm = torch.multinomial(pi, n, replacement=True, generator=g)
    return arm, (torch.rand(n, generator=g) < P_CLICK[arm]).float()


def test_ips_matches_uniform_logging():
    n = 400_000
    arm, click = log(n, PI)
    ips = ips_bce_loss(LOGIT[arm], click, PI[arm])
    exact = F.binary_cross_entropy_with_logits(LOGIT, P_CLICK)
    arm_u, click_u = log(n, torch.full((4,), 0.25))
    uniform = F.binary_cross_entropy_with_logits(LOGIT[arm_u], click_u)
    naive = F.binary_cross_entropy_with_logits(LOGIT[arm], click)
    assert abs(ips - exact) < 0.01 and abs(ips - uniform) < 0.01
    assert abs(naive - exact) > 0.02


def test_ips_clip_bounds_weights():
    click, logit = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 3.0])
    clipped = ips_bce_loss(logit, click, torch.tensor([1.0, 0.001]), clip=1.0)
    assert torch.allclose(clipped, F.binary_cross_entropy_with_logits(logit, click))


def test_dr_pseudo_outcome_is_unbiased_with_a_wrong_q():
    n = 400_000
    arm, click = log(n, PI)
    q = torch.tensor([0.6, 0.1, 0.9, 0.4]).expand(n, -1)
    y = dr_pseudo_outcome(q, arm, click, PI[arm])
    assert torch.allclose(y.mean(0), P_CLICK, atol=0.015)
    assert y.max() > 1 and y.min() < 0
    untouched = torch.ones_like(q, dtype=torch.bool).scatter(1, arm[:, None], False)
    assert torch.equal(y[untouched], q[untouched])


def test_dr_pseudo_outcome_is_right_with_wrong_propensities_and_right_q():
    n = 400_000
    arm, click = log(n, PI)
    y = dr_pseudo_outcome(P_CLICK.expand(n, -1), arm, click, torch.full((n,), 0.25))
    assert torch.allclose(y.mean(0), P_CLICK, atol=0.015)


def test_dr_loss_recovers_click_probabilities_and_ignores_missing_arms():
    n = 50_000
    arm, click = log(n, PI)
    q = torch.full((n, 5), 0.4)
    q[:, 4] = float("nan")
    y = dr_pseudo_outcome(q, arm, click, PI[arm])
    mask = torch.tensor([True] * 4 + [False]).expand(n, -1)
    logit = torch.zeros(5, requires_grad=True)
    opt = torch.optim.Adam([logit], lr=0.1)
    for _ in range(100):
        opt.zero_grad()
        dr_loss(logit.expand(n, -1), y, mask).backward()
        opt.step()
    assert torch.allclose(logit[:4].sigmoid(), P_CLICK, atol=0.03)
    assert logit[4] == 0
