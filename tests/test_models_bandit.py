import pytest
import torch

from datp.models.bandit import ArtworkBandit, BanditConfig
from datp.models.bundle import load_bundle, save_bundle
from datp.models.explore import epsilon_greedy, thompson

L = 20


@pytest.fixture(params=["bandit", "baseline"])
def model(request):
    torch.manual_seed(0)
    m = ArtworkBandit(BanditConfig(n_movies=50, kind=request.param, n_genres=6)).eval()
    if request.param == "baseline":
        m.user.genres.copy_(torch.randint(0, 2, (51, 6)).float())
    return m


@pytest.fixture
def bandit():
    torch.manual_seed(0)
    return ArtworkBandit(BanditConfig(n_movies=50)).eval()


def history(b, n_real, seed=1):
    g = torch.Generator().manual_seed(seed)
    movie, art = torch.zeros(b, L, dtype=torch.int32), torch.zeros(b, L, 512)
    if n_real:
        movie[:, -n_real:] = torch.randint(1, 51, (b, n_real), generator=g, dtype=torch.int32)
        art[:, -n_real:] = torch.randn(b, n_real, 512, generator=g)
    return movie, art


def test_shapes(model):
    movie, art = history(3, 7)
    e_u, att = model.encode_user(movie, art, return_attention=True)
    e_art = model.encode_artwork(torch.randn(3, 5, 512))
    assert e_u.shape == (3, 128) and att.shape == (3, L) and e_art.shape == (3, 5, 128)
    assert torch.allclose(att.sum(1), torch.ones(3)) and (att[:, :-7] == 0).all()
    assert torch.equal(e_u, model.encode_user(movie, art))
    slate = model.score(e_u, e_art)
    assert slate.shape == (3, 5)
    assert torch.allclose(slate[:, 2], model.score(e_u, e_art[:, 2]), atol=1e-5)


def test_padding_is_invisible(model):
    movie, art = history(4, 6)
    noisy = art.clone()
    noisy[:, :-6] = 99.0
    e_u = model.encode_user(movie, art)
    assert torch.allclose(e_u, model.encode_user(movie, noisy), atol=1e-5)
    if model.cfg.kind == "bandit":  # the baseline also reads the history length
        assert torch.allclose(e_u, model.encode_user(movie[:, -6:], art[:, -6:]), atol=1e-5)


def test_history_is_causal(bandit):
    movie, art = history(2, 12)
    before, _ = bandit.user.states(movie.long(), art)
    movie[:, 15], art[:, 15] = movie[:, 15] % 50 + 1, -art[:, 15]
    after, _ = bandit.user.states(movie.long(), art)
    assert torch.allclose(before[:, :15], after[:, :15], atol=1e-6)
    assert all((before[:, i] - after[:, i]).abs().max() > 1e-3 for i in range(15, L))


def test_empty_history_has_finite_outputs_and_gradients(model):
    model.train()
    movie, art = history(2, 0)
    e_u, att = model.encode_user(movie, art, return_attention=True)
    assert e_u.isfinite().all() and (att == 0).all()
    model.score(e_u, model.encode_artwork(torch.randn(2, 5, 512))).sum().backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())


def test_bundle_round_trip(model, tmp_path):
    feats = model.encode_artwork(torch.randn(9, 512)).detach()
    save_bundle(tmp_path, model, feats, {"x": 1})
    loaded, loaded_feats, meta = load_bundle(tmp_path)
    movie, art = history(3, 5)
    slate = torch.randint(0, 9, (3, 5))
    a = model.score(model.encode_user(movie, art), feats[slate])
    b = loaded.score(loaded.encode_user(movie, art), loaded_feats[slate])
    assert torch.equal(a, b) and meta == {"x": 1} and not loaded.training


def frequencies(choice, k):
    return torch.bincount(choice.arm, minlength=k) / len(choice.arm)


MASK = torch.tensor([[True, True, True, False, False]])


def test_epsilon_greedy_propensities_match_frequencies():
    n, g = 20000, torch.Generator().manual_seed(0)
    scores = torch.tensor([[0.1, 0.9, 0.3, float("nan"), 5.0]])
    c = epsilon_greedy(scores.expand(n, -1), MASK.expand(n, -1), 0.3, g)
    assert torch.allclose(c.probs[0], torch.tensor([0.1, 0.8, 0.1, 0, 0]))
    assert torch.equal(c.propensity, c.probs.gather(1, c.arm[:, None]).squeeze(1))
    assert torch.allclose(frequencies(c, 5), c.probs[0], atol=0.015)


def test_slate_without_arms_is_rejected():
    with pytest.raises(ValueError):
        epsilon_greedy(torch.zeros(1, 5), torch.zeros(1, 5, dtype=torch.bool))


def test_thompson_propensities_match_frequencies(bandit):
    n = 2000
    e_u = bandit.encode_user(*history(1, 4)).detach().expand(n, -1)
    # Similar arms, so that dropout noise decides between them.
    e_art = bandit.encode_artwork(torch.randn(1, 1, 512) + 0.3 * torch.randn(1, 5, 512)).detach()
    c = thompson(bandit, e_u, e_art.expand(n, -1, -1), MASK.expand(n, -1), n_draws=25, floor=0.1)
    assert torch.allclose(c.probs.sum(1), torch.ones(n)) and (c.probs[:, 3:] == 0).all()
    assert c.probs[:, :3].max(1).values.mean() < 0.9  # not a degenerate case
    assert torch.allclose(frequencies(c, 5), c.probs.mean(0), atol=0.045)
    # Weighting by the logged propensities counts every arm once, i.e. IPS is unbiased.
    for a in range(3):
        assert abs(((c.arm == a) / c.propensity).mean().item() - 1) < 0.4


def test_thompson_uses_one_network_per_slate(bandit):
    e_u = bandit.encode_user(*history(2, 4))
    same = bandit.encode_artwork(torch.randn(2, 1, 512)).expand(-1, 5, -1)
    draws = bandit.score(e_u, same, mc_dropout=True)
    assert torch.allclose(draws, draws[:, :1].expand(-1, 5), atol=1e-5)
    assert not torch.allclose(draws, bandit.score(e_u, same, mc_dropout=True), atol=1e-4)
