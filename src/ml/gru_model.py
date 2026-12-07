"""Small GRU for one-step-ahead daily return regression."""
import torch
from torch import nn


class GRUModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=32):
        super().__init__()
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.gru(x)
        return self.fc(output[:, -1, :])


def main():
    model = GRUModel()
    with torch.no_grad():
        output = model(torch.randn(16, 30, 1))
    print('Expected: (16, 1); received:', tuple(output.shape))


if __name__ == '__main__':
    main()
