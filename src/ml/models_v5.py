
import torch
import torch.nn as nn
import torch.nn.functional as F


# 1. Causal convolution

class CausalConv1d(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        dilation=1
    ):

        super().__init__()

        self.left_padding = (
            kernel_size - 1
        ) * dilation

        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation
        )

    def forward(self, x):

        x = F.pad(x, (self.left_padding, 0))

        return self.conv(x)


# 2. TCN residual block

class TemporalBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        dilation,
        dropout
    ):

        super().__init__()

        self.network = nn.Sequential(

            CausalConv1d(
                in_channels,
                out_channels,
                kernel_size,
                dilation
            ),

            nn.ReLU(),
            nn.Dropout(dropout),

            CausalConv1d(
                out_channels,
                out_channels,
                kernel_size,
                dilation
            ),

            nn.ReLU(),
            nn.Dropout(dropout)
        )

        if in_channels != out_channels:

            self.residual = nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=1
            )

        else:

            self.residual = nn.Identity()

    def forward(self, x):

        output = self.network(x)

        residual = self.residual(x)

        return F.relu(output + residual)


# 3. Multi-task prediction heads

class MultiTaskHeads(nn.Module):

    def __init__(self, hidden_size, dropout):

        super().__init__()

        self.dropout = nn.Dropout(dropout)

        self.regression = nn.Linear(
            hidden_size, 3
        )

        self.classification = nn.Linear(
            hidden_size, 3
        )

    def forward(self, x):

        x = self.dropout(x)

        returns = self.regression(x)

        logits = self.classification(x)

        return returns, logits


# 4. Multi-task TCN

class TCNV5(nn.Module):

    def __init__(
        self,
        input_size=19,
        hidden_size=32,
        num_layers=3,
        kernel_size=3,
        dropout=0.1
    ):

        super().__init__()

        blocks = []

        in_channels = input_size

        for i in range(num_layers):

            dilation = 2 ** i

            blocks.append(

                TemporalBlock(
                    in_channels=in_channels,
                    out_channels=hidden_size,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout
                )

            )

            in_channels = hidden_size

        self.encoder = nn.Sequential(*blocks)

        self.heads = MultiTaskHeads(
            hidden_size,
            dropout
        )

    def encode(self, x):

        # (B, W, F) -> (B, F, W)

        x = x.transpose(1, 2)

        x = self.encoder(x)

        # (B, H, W) -> (B, W, H)

        return x.transpose(1, 2)

    def forward(self, x):

        sequence = self.encode(x)

        representation = sequence[:, -1, :]

        return self.heads(representation)


# 5. Multi-task GRU

class GRUV5(nn.Module):

    def __init__(
        self,
        input_size=19,
        hidden_size=32,
        num_layers=2,
        dropout=0.1
    ):

        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False
        )

        self.heads = MultiTaskHeads(
            hidden_size,
            dropout
        )

    def encode(self, x):

        sequence, hidden = self.gru(x)

        return sequence

    def forward(self, x):

        sequence = self.encode(x)

        representation = sequence[:, -1, :]

        return self.heads(representation)


# 6. Architecture verification

def test_model(model, X, y_return, y_class):

    model.eval()

    device = X.device

    # Test all supported window sizes

    with torch.no_grad():

        for window_size in [12, 16, 24, 32]:

            dummy = torch.randn(
                4, window_size, 19,
                device=device
            )

            returns, logits = model(dummy)

            assert returns.shape == (4, 3)
            assert logits.shape == (4, 3)

            probabilities = torch.sigmoid(logits)

            assert torch.isfinite(returns).all()
            assert torch.isfinite(logits).all()

            assert (
                (probabilities >= 0)
                & (probabilities <= 1)
            ).all()

        # Verify temporal causality

        modified = X.clone()

        midpoint = X.shape[1] // 2

        modified[:, midpoint:, :] += 10.0

        original_encoding = model.encode(X)

        modified_encoding = model.encode(modified)

        torch.testing.assert_close(

            original_encoding[:, :midpoint, :],

            modified_encoding[:, :midpoint, :],

            rtol=1e-4,
            atol=1e-5
        )

    print("Output shapes: PASSED")
    print("Temporal causality: PASSED")

    # Test one training step on real data

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001
    )

    optimizer.zero_grad(set_to_none=True)

    returns, logits = model(X)

    regression_loss = F.smooth_l1_loss(
        returns,
        y_return * 100.0
    )

    classification_loss = F.binary_cross_entropy_with_logits(
        logits,
        y_class
    )

    loss = regression_loss + classification_loss

    assert torch.isfinite(loss)

    loss.backward()

    # Verify gradients for all trainable parameters

    for name, parameter in model.named_parameters():

        assert parameter.grad is not None, name

        assert torch.isfinite(
            parameter.grad
        ).all(), name

    nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    optimizer.step()

    print("Forward/backward: PASSED")
    print("Optimizer step: PASSED")

    print("Regression loss:", regression_loss.item())

    print(
        "Classification loss:",
        classification_loss.item()
    )

    print("Total loss:", loss.item())

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", parameters)


# 7. Main

if __name__ == "__main__":

    from walk_forward_v5 import (
        load_development,
        create_folds,
        prepare_fold
    )

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    # Use the first walk-forward training partition

    data = load_development()

    folds = create_folds(data)

    prepared = prepare_fold(
        data,
        folds[0],
        window_size=24
    )

    train = prepared["train"]

    X = torch.from_numpy(
        train["X"][:64]
    ).to(device)

    y_return = torch.from_numpy(
        train["y_return"][:64]
    ).to(device)

    y_class = torch.from_numpy(
        train["y_class"][:64]
    ).to(device)

    print("Input shape:", X.shape)
    print("Regression targets:", y_return.shape)
    print("Classification targets:", y_class.shape)

    print("\n========== TCN V5 TEST ==========")

    tcn = TCNV5().to(device)

    test_model(
        tcn,
        X,
        y_return,
        y_class
    )

    print("\n========== GRU V5 TEST ==========")

    gru = GRUV5().to(device)

    test_model(
        gru,
        X,
        y_return,
        y_class
    )

    if device.type == "cuda":

        torch.cuda.synchronize()

        print(
            "\nPeak GPU memory:",
            round(
                torch.cuda.max_memory_allocated()
                / 1024**2,
                2
            ),
            "MB"
        )

    print("\nAll V5 model tests passed.")
    print("Holdout dataset was not loaded.")
