from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from src.ai_manga_studio.queue import TaskQueue


def test_dedup_is_canonical_and_persistent(layout):
    queue = TaskQueue(layout)
    payload = {"text": "台词", "settings": {"voice": "a", "speed": 1}}
    task = queue.enqueue("tts", payload)
    reopened = TaskQueue(layout)
    assert reopened.enqueue("tts", {"settings": {"speed": 1, "voice": "a"}, "text": "台词"}) == task
    assert reopened.enqueue("render", payload).input_hash != task.input_hash
    assert reopened.enqueue("tts", {**payload, "text": "新台词"}).input_hash != task.input_hash


def test_full_state_machine_forbids_skips_and_duplicate_submit(layout):
    queue = TaskQueue(layout)
    key = queue.enqueue("render", {"frames": 816}).input_hash
    assert not queue.record_provider_job(key, "job-1")
    assert not queue.advance(key, "running")
    assert queue.claim_submission(key) and not queue.claim_submission(key)
    assert not queue.advance(key, "running")
    assert queue.record_provider_job(key, "job-1") and queue.record_provider_job(key, "job-1")
    assert not queue.record_provider_job(key, "job-2")
    assert not queue.advance(key, "verified")
    for stage in ("running", "downloading", "verified"):
        assert queue.advance(key, stage) and not queue.advance(key, stage)
    assert TaskQueue(layout).get(key).status == "verified"
    assert not queue.claim_submission(key)


def test_timeout_without_ack_can_only_resume_after_reconciliation(layout):
    time = [100.0]
    queue = TaskQueue(layout, clock=lambda: time[0])
    key = queue.enqueue("tts", {"text": "台词"}).input_hash
    assert queue.claim_submission(key, timeout_seconds=5)
    time[0] += 5
    assert queue.pause_expired() == 1 and queue.pause_expired() == 0
    resumed_queue = TaskQueue(layout, clock=lambda: time[0])
    paused = resumed_queue.get(key)
    assert (paused.status, paused.paused_from, paused.deadline) == ("paused", "submitted", None)
    assert not resumed_queue.resume(key) and not resumed_queue.claim_submission(key)
    assert resumed_queue.record_provider_job(key, "late-receipt")
    assert resumed_queue.resume(key) and not resumed_queue.claim_submission(key)
    assert resumed_queue.get(key).provider_job_id == "late-receipt"
    assert resumed_queue.advance(key, "running")


def test_late_progress_pauses_and_resumes_from_same_stage(layout):
    time = [100.0]
    queue = TaskQueue(layout, clock=lambda: time[0])
    key = queue.enqueue("video", {}).input_hash
    assert queue.claim_submission(key)
    assert queue.record_provider_job(key, "job-1")
    assert queue.advance(key, "running", timeout_seconds=1)
    time[0] += 2
    assert not queue.advance(key, "downloading")
    assert queue.get(key).paused_from == "running"
    assert queue.resume(key)
    assert queue.advance(key, "downloading", timeout_seconds=1)
    time[0] += 2
    assert queue.pause_expired() == 1 and queue.get(key).paused_from == "downloading"
    assert queue.resume(key) and queue.advance(key, "verified")


def test_concurrent_workers_can_only_claim_once(layout):
    queue = TaskQueue(layout)
    payload = {"frames": 816}
    barrier = Barrier(4, timeout=10)

    def worker(_):
        barrier.wait()
        key = queue.enqueue("video", payload).input_hash
        return key, queue.claim_submission(key)

    with ThreadPoolExecutor(max_workers=4) as workers:
        results = list(workers.map(worker, range(4)))
    assert len({key for key, _ in results}) == 1
    assert sum(claimed for _, claimed in results) == 1


def test_reject_non_finite_inputs_and_timeout(layout):
    queue = TaskQueue(layout)
    with pytest.raises(ValueError):
        queue.enqueue("tts", {"speed": float("nan")})
    key = queue.enqueue("tts", {"text": "line"}).input_hash
    with pytest.raises(ValueError):
        queue.claim_submission(key, timeout_seconds=float("inf"))
    assert queue.get(key).status == "pending"
