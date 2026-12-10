from localdoc_finder.domain.reachability import ReachabilityBreaker


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_allows_calls_until_tripped() -> None:
    assert ReachabilityBreaker(Clock()).retry_in() is None


def test_blocks_for_the_cooldown_then_lets_a_probe_through() -> None:
    clock = Clock()
    breaker = ReachabilityBreaker(clock, cooldown_seconds=30)
    breaker.trip()
    assert breaker.retry_in() == 30
    clock.now += 12
    assert breaker.retry_in() == 18
    clock.now += 18
    assert breaker.retry_in() is None
    assert breaker.retry_in() is None  # stays open until the next trip


def test_clear_forgets_the_outage() -> None:
    breaker = ReachabilityBreaker(Clock())
    breaker.trip()
    breaker.clear()
    assert breaker.retry_in() is None


def test_a_new_trip_restarts_the_cooldown() -> None:
    clock = Clock()
    breaker = ReachabilityBreaker(clock, cooldown_seconds=30)
    breaker.trip()
    clock.now += 25
    breaker.trip()
    assert breaker.retry_in() == 30
