import torch

from ..models.ncf.model import GMF, NeuMF, MLP

NUM_USER = 10000
NUM_ITEM = 1000
EMBED_DIM = 8
BATCH_SIZE = 4


class TestModel:
    def test_gmf_forward_shape(self):
        u = torch.randint(0, NUM_USER, (BATCH_SIZE,))
        i = torch.randint(0, NUM_ITEM, (BATCH_SIZE,))
        model = GMF(NUM_USER, NUM_ITEM, EMBED_DIM)

        y = model(u, i)

        assert y.shape == torch.Size((BATCH_SIZE, 1))

    def test_mlp_forward_shape(self):
        u = torch.randint(0, NUM_USER, (BATCH_SIZE,))
        i = torch.randint(0, NUM_ITEM, (BATCH_SIZE,))
        model = MLP(NUM_USER, NUM_ITEM, EMBED_DIM)

        y = model(u, i)

        assert y.shape == torch.Size((BATCH_SIZE, 1))

    def test_neumf_forward_shape(self):
        u = torch.randint(0, NUM_USER, (BATCH_SIZE,))
        i = torch.randint(0, NUM_ITEM, (BATCH_SIZE,))
        model = NeuMF(NUM_USER, NUM_ITEM, EMBED_DIM, EMBED_DIM)

        y = model(u, i)

        assert y.shape == torch.Size((BATCH_SIZE, 1))
