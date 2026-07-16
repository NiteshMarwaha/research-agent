"""
Circuit breaker — opens after a threshold of consecutive failures and resets after a timeout, so a downstream outage doesn't cascade into endless retries.
"""

import time

class CircuitBreaker:
    def __init__(self, threshold: int = 5, timeout: int = 60):
        self.failures = 0
        self.threshold = threshold
        self.timeout = timeout
        self.opened_at = None

    def call(self, fn, *args):
        if self.opened_at and time.time() - self.opened_at < self.timeout:
            return None  # circuit open
        try:
            r = fn(*args)
            self.failures = 0
            return r
        except Exception:
            self.failures += 1
            if self.failures >= self.threshold:
                self.opened_at = time.time()