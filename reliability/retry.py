"""
Retry decorator with exponential backoff — 1s -> 2s -> 4s plus jitter.
"""
import logging
import random
import time
from functools import wraps

logger = logging.getLogger(__name__)

def retry(max_attempts: int = 3, backoff: float = 1.0):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kw):
            for attempt in range(max_attempts):
                try:
                    return fn(*args, **kw)
                except Exception as e:
                    if attempt == max_attempts - 1:
                        raise
                    wait = backoff * (2 ** attempt) + random.uniform(0, 0.5)
                    logger.warning(f"{fn.__name__} failed (attempt {attempt + 1}): {e}. Retry in {wait:.1f}s")
                    time.sleep(wait)
        return wrapper
    return decorator