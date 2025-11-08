# Rate Limiter - Async Token Bucket Implementation

A simple, async rate limiter for Python that helps you control API request rates using the token bucket algorithm.

---

## The Complete Code

```python
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import List

logger = logging.getLogger(__name__)


@dataclass
class TimeWindow:
    """Represents a time window for rate limiting"""
    requests: int  # Max requests allowed in this window
    seconds: int   # Window duration in seconds
    name: str      # Human readable name for the window (e.g. "per_second", "per_minute")


class RateLimiter:
    def __init__(self, windows: List[TimeWindow]):
        """
        Initialize rate limiter with multiple time windows.

        Args:
            windows: List of TimeWindow objects defining rate limits
                    e.g. [TimeWindow(3, 1, "per_second"), TimeWindow(10, 60, "per_minute")] means
                    max 3 requests per second AND max 10 requests per minute
        """
        self.windows = windows
        self._buckets = {
            window.name: {
                'max': window.requests,
                'window': window.seconds,
                'tokens': window.requests,
                'last_refill': time.monotonic(),
                'name': window.name,
            }
            for window in windows
        }
        self._lock = asyncio.Lock()
        self._waiting_count = 0

    def _refill_tokens(self) -> None:
        """Refill tokens for buckets where the time window has elapsed."""
        now = time.monotonic()
        for bucket in self._buckets.values():
            elapsed = now - bucket['last_refill']
            if elapsed >= bucket['window']:
                old_tokens = bucket['tokens']
                bucket['tokens'] = bucket['max']
                bucket['last_refill'] = now
                logger.info(
                    f"Rate bucket refilled: {old_tokens}->{bucket['tokens']} tokens "
                    f"for window {bucket['name']} ({bucket['window']}s)",
                )

    def _get_bucket_status(self) -> None:
        """Log detailed status of all buckets."""
        now = time.monotonic()
        for bucket in self._buckets.values():
            elapsed = now - bucket['last_refill']
            time_left = max(0, bucket['window'] - elapsed)
            logger.info(
                f"Bucket {bucket['name']}: {bucket['tokens']}/{bucket['max']} tokens, "
                f"window: {elapsed:.2f}/{bucket['window']}s elapsed, "
                f"{time_left:.2f}s until refill",
            )

    async def wait_for_token(self) -> None:
        """Wait until a token is available in all buckets."""
        while True:
            async with self._lock:
                logger.debug('Checking token availability...')
                self._refill_tokens()
                self._get_bucket_status()

                # If we have tokens in all buckets, consume and return
                if all(bucket['tokens'] > 0 for bucket in self._buckets.values()):
                    for bucket in self._buckets.values():
                        bucket['tokens'] -= 1
                        logger.info(
                            f"Consumed token from {bucket['name']}: "
                            f"{bucket['tokens']}/{bucket['max']} remaining",
                        )
                    return

                # Calculate minimum wait time across all empty buckets
                now = time.monotonic()
                wait_time = float('inf')
                limiting_bucket = None

                for bucket in self._buckets.values():
                    if bucket['tokens'] <= 0:
                        time_to_refill = bucket['window'] - \
                            (now - bucket['last_refill'])
                        if time_to_refill < wait_time:
                            wait_time = time_to_refill
                            limiting_bucket = bucket['name']

                logger.info(
                    f"Rate limit hit on bucket {limiting_bucket}. "
                    f"Waiting for {wait_time:.2f}s...",
                )

            # Release lock while waiting
            await asyncio.sleep(max(0, wait_time))

    async def acquire(self) -> None:
        """
        Acquire permission to make a request. Will block until a request can be made.
        Handles multiple time windows simultaneously.
        """
        try:
            async with self._lock:
                self._waiting_count += 1
                logger.info(
                    f"Rate limiter: {self._waiting_count} requests waiting",
                )

            await self.wait_for_token()

            logger.info('Request permitted')

        finally:
            async with self._lock:
                self._waiting_count -= 1
                logger.debug(f"Requests still waiting: {self._waiting_count}")

    async def __aenter__(self):
        await self.acquire()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass
```

---

## How It Works

The rate limiter uses a **token bucket algorithm**:

1. Each time window has a bucket with tokens
2. Each request consumes one token from all buckets
3. If tokens are available in ALL buckets → request proceeds
4. If any bucket is empty → request waits until that bucket refills
5. Buckets automatically refill after their time window elapses

**Example:** With `TimeWindow(10, 60, "per_minute")`:
- Bucket starts with 10 tokens
- Each request consumes 1 token
- After 60 seconds, bucket refills to 10 tokens
- Max 10 requests per 60 seconds

---

## Simple Usage Example

### Basic Usage with OpenAI API

```python
import asyncio
from openai import AsyncOpenAI
from rate_limiter import RateLimiter, TimeWindow

# Create rate limiter: 3 requests per second, 50 per minute
rate_limiter = RateLimiter([
    TimeWindow(requests=3, seconds=1, name="per_second"),
    TimeWindow(requests=50, seconds=60, name="per_minute"),
])

client = AsyncOpenAI(api_key="your-api-key")

async def call_openai(prompt: str):
    """Call OpenAI API with rate limiting"""
    async with rate_limiter:
        response = await client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content

# Use it
async def main():
    # These will be rate limited automatically
    result1 = await call_openai("What is Python?")
    result2 = await call_openai("What is async programming?")
    result3 = await call_openai("What is a token bucket?")
    
    print(result1)
    print(result2)
    print(result3)

asyncio.run(main())
```

---

## Complete LLM Service Example

Here's a complete example of using the rate limiter in a service class:

```python
import asyncio
import time
import logging
from typing import ClassVar, Dict, Any
from openai import AsyncOpenAI
from rate_limiter import RateLimiter, TimeWindow

logger = logging.getLogger(__name__)


class LLMService:
    """
    Service for making LLM API calls with automatic rate limiting.
    """
    
    # Class-level rate limiter - shared across all instances
    _rate_limiter: ClassVar[RateLimiter] = RateLimiter([
        TimeWindow(requests=3, seconds=1, name='per_second'),
        TimeWindow(requests=50, seconds=60, name='per_minute'),
    ])
    
    def __init__(self, api_key: str):
        self.client = AsyncOpenAI(api_key=api_key)
    
    async def generate_completion(self, prompt: str, model: str = "gpt-3.5-turbo") -> str:
        """
        Generate a completion from the LLM with rate limiting.
        
        Args:
            prompt: The prompt to send to the LLM
            model: The model to use
            
        Returns:
            The generated text
        """
        start_time = time.time()
        
        try:
            logger.info(f"Starting LLM request for prompt: {prompt[:50]}...")
            
            # Wait for rate limiter
            async with LLMService._rate_limiter:
                # Make the actual API call
                response = await self.client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}]
                )
                
                result = response.choices[0].message.content
                elapsed = time.time() - start_time
                
                logger.info(f"LLM request completed in {elapsed:.2f}s")
                return result
                
        except Exception as e:
            elapsed = time.time() - start_time
            logger.error(f"LLM request failed after {elapsed:.2f}s: {e}")
            raise
    
    async def generate_batch(self, prompts: list[str]) -> list[str]:
        """
        Generate completions for multiple prompts with rate limiting.
        
        Args:
            prompts: List of prompts
            
        Returns:
            List of generated texts
        """
        tasks = [self.generate_completion(prompt) for prompt in prompts]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        return results


# Usage Example
async def main():
    # Initialize service
    llm_service = LLMService(api_key="your-api-key")
    
    # Single request
    result = await llm_service.generate_completion("Explain rate limiting")
    print(result)
    
    # Batch requests (automatically rate limited)
    prompts = [
        "What is Python?",
        "What is async programming?",
        "What is rate limiting?",
        "What is a token bucket?",
        "What is an API?",
    ]
    
    results = await llm_service.generate_batch(prompts)
    for i, result in enumerate(results):
        print(f"\nPrompt {i+1}: {prompts[i]}")
        print(f"Response: {result}")


if __name__ == "__main__":
    asyncio.run(main())
```

---

## Why Use a Class-Level Rate Limiter?

```python
class LLMService:
    # ✅ CORRECT: Class-level rate limiter (shared across all instances)
    _rate_limiter: ClassVar[RateLimiter] = RateLimiter([
        TimeWindow(requests=50, seconds=60, name='per_minute')
    ])
```

**Benefits:**
- All instances of `LLMService` share the same rate limiter
- Rate limits are enforced globally across your application
- Prevents creating multiple uncoordinated rate limiters

**Bad Example:**
```python
class LLMService:
    def __init__(self):
        # ❌ WRONG: Creates a new rate limiter for each instance
        self.rate_limiter = RateLimiter([...])
```

---

## Multiple Time Windows

You can enforce multiple rate limits simultaneously:

```python
rate_limiter = RateLimiter([
    TimeWindow(requests=3, seconds=1, name="per_second"),      # 3 per second
    TimeWindow(requests=50, seconds=60, name="per_minute"),    # 50 per minute  
    TimeWindow(requests=1000, seconds=3600, name="per_hour"),  # 1000 per hour
])
```

**How it works:**
- A request needs tokens from ALL buckets
- If any bucket is empty, the request waits
- Most restrictive limit takes precedence

---

## Other Use Cases

### 1. API Client

```python
class APIClient:
    _rate_limiter = RateLimiter([
        TimeWindow(requests=10, seconds=1, name="per_second")
    ])
    
    async def make_request(self, endpoint: str, data: dict):
        async with APIClient._rate_limiter:
            response = await self.http_client.post(endpoint, json=data)
            return response.json()
```

### 2. Web Scraper

```python
class WebScraper:
    _rate_limiter = RateLimiter([
        TimeWindow(requests=1, seconds=2, name="per_2_seconds")  # Be polite!
    ])
    
    async def scrape_url(self, url: str):
        async with WebScraper._rate_limiter:
            response = await self.http_client.get(url)
            return response.text
```

### 3. Database Operations

```python
class DatabaseService:
    _rate_limiter = RateLimiter([
        TimeWindow(requests=100, seconds=1, name="per_second")
    ])
    
    async def bulk_insert(self, records: list):
        for record in records:
            async with DatabaseService._rate_limiter:
                await self.db.insert(record)
```

---

## Testing

Simple test to verify rate limiting works:

```python
import asyncio
import time
from rate_limiter import RateLimiter, TimeWindow

async def test_rate_limiter():
    # Allow 2 requests per second
    limiter = RateLimiter([
        TimeWindow(requests=2, seconds=1, name="per_second")
    ])
    
    start = time.time()
    
    # Make 5 requests
    for i in range(5):
        async with limiter:
            elapsed = time.time() - start
            print(f"Request {i+1} completed at {elapsed:.2f}s")
    
    total_time = time.time() - start
    print(f"\nTotal time for 5 requests: {total_time:.2f}s")
    print("Expected: ~2 seconds (2 requests immediately, wait 1s, 2 more, wait 1s, 1 more)")

asyncio.run(test_rate_limiter())
```

**Expected Output:**
```
Request 1 completed at 0.00s
Request 2 completed at 0.00s
Request 3 completed at 1.00s
Request 4 completed at 1.00s
Request 5 completed at 2.00s

Total time for 5 requests: 2.00s
```

---

## Configuration Tips

### OpenAI Rate Limits
```python
# GPT-3.5 Turbo (Tier 1)
RateLimiter([
    TimeWindow(requests=3, seconds=1, name="per_second"),
    TimeWindow(requests=200, seconds=60, name="per_minute"),
])

# GPT-4 (Tier 1)
RateLimiter([
    TimeWindow(requests=500, seconds=60, name="per_minute"),
])
```

### Anthropic Claude
```python
RateLimiter([
    TimeWindow(requests=5, seconds=1, name="per_second"),
    TimeWindow(requests=1000, seconds=60, name="per_minute"),
])
```

### Custom Conservative Limits
```python
# When you want to be extra careful
RateLimiter([
    TimeWindow(requests=1, seconds=2, name="per_2_seconds"),  # Very conservative
])
```

---

## Common Issues

### Issue: "My requests are too slow"

**Check:** Are your rate limits too restrictive?

**Solution:** Increase the limits:
```python
# From this
RateLimiter([TimeWindow(requests=1, seconds=1, name="per_second")])

# To this
RateLimiter([TimeWindow(requests=10, seconds=1, name="per_second")])
```

### Issue: "Still getting rate limit errors from API"

**Check:** Are you using a class-level rate limiter?

**Solution:** Use `ClassVar`:
```python
from typing import ClassVar

class MyService:
    _rate_limiter: ClassVar[RateLimiter] = RateLimiter([...])
```

---

## Summary

**What it does:**
- Controls the rate of API requests using token buckets
- Supports multiple time windows (per second, per minute, per hour, etc.)
- Automatically queues and delays requests when limits are hit
- Works seamlessly with async/await

**When to use it:**
- Calling LLM APIs (OpenAI, Anthropic, etc.)
- Web scraping
- Any external API with rate limits
- Protecting your own API from overload

**How to use it:**
1. Create a rate limiter with your desired time windows
2. Use `async with rate_limiter:` before your API call
3. That's it! The rate limiter handles the rest

**Key principle:**
> Use a shared, class-level rate limiter so all parts of your application respect the same limits.

---

**License:** MIT  
**Python Version:** 3.7+  
**Dependencies:** asyncio (built-in)
