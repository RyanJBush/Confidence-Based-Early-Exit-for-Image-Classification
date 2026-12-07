"""One small CNN with one auxiliary early-exit head.

    input (1x28x28)
      -> stem        (cheap: 2 convs at 28x28, pool -> 32x14x14)
          -> exit_head   (auxiliary: pool to 4x4 -> linear)      [early path]
          -> deep        (expensive: 4 convs, 2 pools -> 128x3x3) [full path]
              -> final_head  (linear)

The deep block holds most of the multiply-accumulates, so skipping it is
the only source of any latency saving.
"""

import torch
from torch import nn

NUM_CLASSES = 10


def _conv(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class EarlyExitCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.stem = nn.Sequential(_conv(1, 16), _conv(16, 32), nn.MaxPool2d(2))  # 32x14x14
        self.exit_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(4),  # 32x4x4
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, num_classes),
        )
        self.deep = nn.Sequential(
            _conv(32, 64), _conv(64, 64), nn.MaxPool2d(2),  # 64x7x7
            _conv(64, 128), _conv(128, 128), nn.MaxPool2d(2),  # 128x3x3
            nn.Flatten(),
        )
        self.final_head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128 * 3 * 3, num_classes))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Training forward: returns (exit_logits, final_logits)."""
        h = self.stem(x)
        return self.exit_head(h), self.final_head(self.deep(h))


def count_macs() -> dict[str, int]:
    """Analytic multiply-accumulate counts per block for one 28x28 image (convs + linears)."""
    conv = lambda hw, cin, cout: hw * hw * cin * cout * 9  # noqa: E731
    stem = conv(28, 1, 16) + conv(28, 16, 32)
    exit_head = 32 * 16 * NUM_CLASSES
    deep = conv(14, 32, 64) + conv(14, 64, 64) + conv(7, 64, 128) + conv(7, 128, 128)
    final_head = 128 * 9 * NUM_CLASSES
    return {"stem": stem, "exit_head": exit_head, "deep": deep, "final_head": final_head}
