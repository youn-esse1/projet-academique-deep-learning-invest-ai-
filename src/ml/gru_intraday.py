
# ============================================================
# INVEST AI - INTRADAY GRU MODEL
# ============================================================

# 1. IMPORT LIBRARIES

import torch
import torch.nn as nn


# 2. MODEL ARCHITECTURE

class GRUIntraday(nn.Module):

    def __init__(self, input_size=4, hidden_size=32):
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, hidden = self.gru(x)

        last_output = output[:, -1, :]

        prediction = self.fc(last_output)

        return prediction


# 3. MODEL TEST

if __name__ == "__main__":
    model = GRUIntraday()

    X = torch.randn(16, 24, 4)

    with torch.no_grad():
        y = model(X)

    print("Input:", X.shape)
    print("Output:", y.shape)
