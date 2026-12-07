"""Simple, transparent long-only strategy; NOT an adaptive LLM agent."""


class StrategyAgent:
    def __init__(self, threshold):
        self.threshold = float(threshold)

    def decide(self, predicted_return, shares_held):
        if predicted_return > self.threshold:
            return 'BUY'
        if predicted_return < -self.threshold and shares_held > 0:
            return 'SELL'
        return 'HOLD'
