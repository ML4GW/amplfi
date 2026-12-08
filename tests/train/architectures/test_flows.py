import pytest
import torch

from amplfi.train.architectures.embeddings import ResNet
from amplfi.train.architectures.flows import NSF, FlowArchitecture


@pytest.fixture(params=[2, 10])
def param_dim(request):
    return request.param


@pytest.fixture(params=[512, 1024])
def strain_dim(request):
    return request.param


@pytest.fixture(params=[10, 12])
def context_dim(request):
    return request.param


@pytest.fixture(params=[1, 2, 3])
def n_ifos(request):
    return request.param


@pytest.fixture(params=[1, 2, 4])
def num_transforms(request):
    return request.param


def test_coupling_flow(
    param_dim, strain_dim, context_dim, n_ifos, num_transforms
):
    data = torch.randn((100, param_dim))
    strain = (torch.randn((100, n_ifos, strain_dim)), None)

    embedding = ResNet(n_ifos, layers=[1, 1], context_dim=context_dim)

    flow = NSF(
        param_dim,
        embedding,
        passes=2,
        transforms=num_transforms,
    )
    log_likelihoods = flow.log_prob(data, context=strain)

    assert log_likelihoods.shape == (len(data),)


def test_autoregressive_flow(
    param_dim, strain_dim, context_dim, n_ifos, num_transforms
):
    data = torch.randn((100, param_dim))
    strain = (torch.randn((100, n_ifos, strain_dim)), None)

    embedding = ResNet(n_ifos, layers=[1, 1], context_dim=context_dim)

    flow = NSF(
        param_dim,
        embedding,
        transforms=num_transforms,
    )
    log_likelihoods = flow.log_prob(data, context=strain)
    assert log_likelihoods.shape == (len(data),)


@pytest.mark.parametrize(
    "prefix", ["model.embedding_net.", "model.embedding."]
)
def test_embedding_weights_backfill_decimator_buffers(prefix, tmp_path):
    embedding = torch.nn.Linear(1, 1, bias=False)
    embedding.decimator = torch.nn.Module()
    embedding.decimator.register_buffer("_seg0_idx", torch.tensor([0, 2]))
    embedding.decimator.register_buffer("_seg1_idx", torch.tensor([4, 6]))

    weight = torch.tensor([[2.0]])
    saved_indices = torch.tensor([4, 7])
    checkpoint = tmp_path / "embedding.ckpt"
    torch.save(
        {
            "state_dict": {
                prefix + "weight": weight,
                prefix + "decimator._seg1_idx": saved_indices,
            }
        },
        checkpoint,
    )

    flow = FlowArchitecture(1, embedding, embedding_weights=checkpoint)

    torch.testing.assert_close(flow.embedding_net.weight, weight)
    torch.testing.assert_close(
        embedding.decimator._seg0_idx, torch.tensor([0, 2])
    )
    torch.testing.assert_close(embedding.decimator._seg1_idx, saved_indices)
