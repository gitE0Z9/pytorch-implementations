from math import ceil

import pytest
import torch

from ..models.aacn.model import AAResNet
from ..models.aacn.network import (
    AABottleNeck,
    AttentionAugmentedConv2d,
    RelativePositionAttention2d,
)

BATCH_SIZE = 2
INPUT_CHANNEL = 3
OUTPUT_SIZE = 5
FEATURE_MAP_SIZE = 13


class TestNetwork:
    @pytest.mark.parametrize(
        "input_channel,output_channel",
        [
            [64, 128],
            [128, 128],
        ],
    )
    def test_attention_augmented_conv2d_forward_shape(
        self, input_channel: int, output_channel: int
    ):
        x = torch.randn(BATCH_SIZE, input_channel, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = AttentionAugmentedConv2d(
            input_channel,
            output_channel,
            3,
            (FEATURE_MAP_SIZE, FEATURE_MAP_SIZE),
        )
        y = model(x)

        assert y.shape == torch.Size(
            (BATCH_SIZE, output_channel, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        )

    @pytest.mark.parametrize(
        "output_channel,key_ratio,value_ratio,num_head,expected_key_dim,expected_value_dim",
        [
            [128, 0.2, 0.1, 8, 24, 16],
            [512, 0.2, 0.1, 8, 104, 48],
            [256, 0.25, 0.25, 8, 64, 64],
        ],
    )
    def test_attention_augmented_conv2d_attention_depth(
        self,
        output_channel: int,
        key_ratio: float,
        value_ratio: float,
        num_head: int,
        expected_key_dim: int,
        expected_value_dim: int,
    ):
        x = torch.randn(BATCH_SIZE, 64, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = AttentionAugmentedConv2d(
            64,
            output_channel,
            3,
            (FEATURE_MAP_SIZE, FEATURE_MAP_SIZE),
            key_ratio=key_ratio,
            value_ratio=value_ratio,
            num_head=num_head,
        )
        y = model.get_attention_output(x)

        assert model.key_dim == expected_key_dim
        assert model.value_dim == expected_value_dim
        assert y.shape == torch.Size(
            (BATCH_SIZE, expected_value_dim, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        )

    def test_attention_augmented_conv2d_translation_equivariance(self):
        """relative embedding only depends on key position - query position"""
        model = AttentionAugmentedConv2d(8, 16, 3, (FEATURE_MAP_SIZE, FEATURE_MAP_SIZE))

        assert model.index_h[0, 0] == model.index_h[3, 3]
        assert model.index_w[1, 2] == model.index_w[4, 5]

    @pytest.mark.parametrize(
        "num_head,head_key_dim,head_value_dim,feature_map_size",
        [
            [8, 4, 2, (5, 7)],
            [4, 8, 8, (7, 5)],
        ],
    )
    def test_relative_position_attention_2d_forward_shape(
        self,
        num_head: int,
        head_key_dim: int,
        head_value_dim: int,
        feature_map_size: tuple[int, int],
    ):
        q = torch.randn(BATCH_SIZE, num_head * head_key_dim, *feature_map_size)
        k = torch.randn(BATCH_SIZE, num_head * head_key_dim, *feature_map_size)
        v = torch.randn(BATCH_SIZE, num_head * head_value_dim, *feature_map_size)
        model = RelativePositionAttention2d(num_head, head_key_dim, feature_map_size)
        y = model(q, k, v)

        assert y.shape == torch.Size(
            (BATCH_SIZE, num_head * head_value_dim, *feature_map_size)
        )

    @pytest.mark.parametrize("feature_map_size", [(5, 7), (7, 5)])
    def test_relative_position_attention_2d_index(
        self, feature_map_size: tuple[int, int]
    ):
        """relative embedding index only depends on key position - query position"""
        h, w = feature_map_size
        model = RelativePositionAttention2d(8, 4, feature_map_size)

        pos_h, pos_w = torch.arange(h), torch.arange(w)
        assert torch.equal(model.index_h, pos_h[None, :] - pos_h[:, None] + h - 1)
        assert torch.equal(model.index_w, pos_w[None, :] - pos_w[:, None] + w - 1)

    @pytest.mark.parametrize(
        "input_channel,hidden_dim,stride,downsample",
        [
            [256, 128, 2, False],
            [512, 128, 1, False],
            [256, 128, 2, True],
            [512, 128, 1, True],
        ],
    )
    def test_aa_bottleneck_forward_shape(
        self,
        input_channel: int,
        hidden_dim: int,
        stride: int,
        downsample: bool,
    ):
        output_map_size = ceil(FEATURE_MAP_SIZE / stride)
        x = torch.randn(BATCH_SIZE, input_channel, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = AABottleNeck(
            input_channel,
            hidden_dim,
            (output_map_size, output_map_size),
            stride=stride,
            downsample=downsample,
        )
        y = model(x)

        assert y.shape == torch.Size(
            (BATCH_SIZE, hidden_dim * 4, output_map_size, output_map_size)
        )


class TestModel:
    @pytest.mark.parametrize("key", [50, 101])
    @pytest.mark.parametrize("image_size", [224, 96])
    @pytest.mark.parametrize("key_ratio,value_ratio", [[0.2, 0.1], [0.25, 0.25]])
    @pytest.mark.parametrize("downsample", [True, False])
    def test_aa_resnet_forward_shape(
        self,
        key: int,
        image_size: int,
        key_ratio: float,
        value_ratio: float,
        downsample: bool,
    ):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, image_size, image_size)
        model = AAResNet(
            INPUT_CHANNEL,
            OUTPUT_SIZE,
            image_size=image_size,
            key=key,
            key_ratio=key_ratio,
            value_ratio=value_ratio,
            downsample=downsample,
        )
        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))

    @pytest.mark.parametrize(
        "downsample,expected_map_sizes",
        [
            [True, [(14, 14), (14, 14), (7, 7)]],
            [False, [(28, 28), (14, 14), (7, 7)]],
        ],
    )
    def test_aa_resnet_attention_feature_map_size(
        self,
        downsample: bool,
        expected_map_sizes: list[tuple[int, int]],
    ):
        model = AAResNet(INPUT_CHANNEL, OUTPUT_SIZE, downsample=downsample)

        assert [
            stage[0].block.layers[1].conv.attention.feature_map_size
            for stage in model.blocks[1:]
        ] == expected_map_sizes
