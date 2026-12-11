from localdoc_finder.domain.stopwatch import Stopwatch, log_fields


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_laps_split_the_elapsed_time_into_stages() -> None:
    clock = FakeClock()
    watch = Stopwatch(clock)
    clock.now += 0.25
    assert watch.lap("retrieval") == 250
    clock.now += 1.5
    assert watch.lap("first_token") == 1500
    assert watch.stages == {"retrieval": 250, "first_token": 1500}
    assert watch.total_ms == 1750


def test_a_repeated_stage_adds_up() -> None:
    clock = FakeClock()
    watch = Stopwatch(clock)
    clock.now += 0.1
    watch.lap("request")
    clock.now += 0.2
    watch.lap("request")
    assert watch.stages == {"request": 300}


def test_stages_are_a_copy() -> None:
    watch = Stopwatch(FakeClock())
    watch.stages["x"] = 1
    assert watch.stages == {}


def test_log_fields_name_every_stage_in_milliseconds() -> None:
    assert log_fields({"retrieval": 12}, 40) == {"retrieval_ms": 12, "total_ms": 40}
