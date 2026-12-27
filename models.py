"""Compact ResNet12, support-only moment calibration, and one-step exact MAML."""
import torch
from torch import nn
import torch.nn.functional as F
from torch.func import functional_call


class ResidualBlock(nn.Module):
    def __init__(self, incoming, width):
        super().__init__()
        layers = []
        for i in range(3):
            layers.extend([nn.Conv2d(incoming if i == 0 else width, width, 3, padding=1, bias=False),
                           nn.GroupNorm(4, width)])
            if i < 2:
                layers.append(nn.LeakyReLU(0.1))
        self.branch = nn.Sequential(*layers)
        self.skip = nn.Conv2d(incoming, width, 1, bias=False)

    def forward(self, x):
        return F.max_pool2d(F.leaky_relu(self.branch(x) + self.skip(x), 0.1), 2)


class Network(nn.Module):
    def __init__(self, classes, widths=(16, 24, 40, 64)):
        super().__init__()
        self.blocks = nn.Sequential(*(ResidualBlock(i, o) for i, o in zip((3, *widths), widths)))
        self.head = nn.Linear(widths[-1], classes)

    def encode(self, x):
        return self.blocks((x - 0.5) / 0.25).mean((-2, -1))

    def forward(self, x):
        return self.head(self.encode(x))


def light(x, brightness=1.0, contrast=1.0):
    mean = x.mean(dim=(-3, -2, -1), keepdim=True)
    return ((mean + (x - mean) * contrast) * brightness).clamp(0, 1)


SUPPORT_VIEWS = [(1., 1.), (.8, .85), (1.2, 1.15)]
CONDITIONS = {"clean": (1., 1.), "dark": (.65, 1.), "bright": (1.35, 1.),
              "contrast_075": (1., .75), "contrast_050": (1., .5), "contrast_025": (1., .25)}


def align_loss(clean, changed):
    # Pairwise feature drift plus alignment of channel-wise batch moments.
    a, b = clean.float(), changed.float()
    moments = (a.mean(0) - b.mean(0)).square().mean()
    moments += (a.var(0, unbiased=False).add(1e-5).sqrt() -
                b.var(0, unbiased=False).add(1e-5).sqrt()).square().mean()
    return moments + (1 - F.cosine_similarity(a, b)).mean()


def task_classifier(support, prior_mean, prior_var, calibrated=True, update="weighted"):
    """Support is [class, shot, view, channel]. All statistics exclude queries."""
    original = support[:, :, 0, :].flatten(0, 1)
    if calibrated:
        # Equal contribution from task and base populations, including between-mean variance.
        mean = .5 * (original.mean(0) + prior_mean)
        variance = .5 * (original.var(0, unbiased=False) + prior_var)
        variance += .25 * (original.mean(0) - prior_mean).square()
        scale = (variance + 1e-4).rsqrt()
    else:
        mean, scale = torch.zeros_like(prior_mean), torch.ones_like(prior_var)
    views = F.normalize((support - mean) * scale, dim=-1)
    if update == "weighted":
        similarity = (views * views[:, :, :1]).sum(-1, keepdim=True)
        feature = (views * (similarity / .1).softmax(2)).sum(2)
    elif update == "equal":
        feature = views.mean(2)
    else:
        feature = views[:, :, 0]
    return mean, scale, F.normalize(feature.mean(1), dim=-1)


def classify(query, state):
    mean, scale, proto = state
    return F.normalize((query - mean) * scale, dim=-1) @ proto.T


def adapt(net, support, labels, inner_lr, higher_order):
    params = dict(net.named_parameters())
    loss = F.cross_entropy(functional_call(net, params, (support,)), labels)
    grads = torch.autograd.grad(loss, tuple(params.values()), create_graph=higher_order)
    return {name: weight - inner_lr * grad for (name, weight), grad in zip(params.items(), grads)}
