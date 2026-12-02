"""Request bounds and local cooldown for the opt-in Werewolf safeguards."""

from queue import Empty, Queue
from threading import Thread
from time import monotonic

from examples.llm.providers import ProviderError
from examples.llm_agent import _accepts_timeout


class DecisionTimeout(ProviderError):
    """The wall-clock wait elapsed before the HTTP exchange finished."""


class BoundedProvider:
    def __init__(self, inner):
        self._inner = inner
        self._takes_timeout = _accepts_timeout(inner)
        self._worker = None
        self._blocked_until = 0.0
        self.last_request = {}

    @property
    def available(self):
        return monotonic() >= self._blocked_until and (self._worker is None or not self._worker.is_alive())

    def complete_structured(self, messages, name, schema, *, timeout=None):
        self.last_request = {}
        if timeout is None:
            return self._inner.complete_structured(messages, name, schema)
        result = Queue(maxsize=1)

        def request():
            try:
                options = {"timeout": timeout} if self._takes_timeout else {}
                answer = self._inner.complete_structured(list(messages), name, schema, **options)
                failure = None
            except Exception as exc:
                answer, failure = None, exc
                if isinstance(exc, ProviderError) and exc.status == 429:
                    self._blocked_until = monotonic() + max(1.0, exc.retry_after or 10.0)
            result.put((answer, failure, dict(getattr(self._inner, "last_request", {}))))

        # HTTPX bounds I/O stages, so also bound the caller's wall-clock wait.
        # A late request can drain in the background, but cannot overlap another.
        deadline = monotonic() + timeout
        self._worker = Thread(target=request, daemon=True)
        self._worker.start()
        try:
            answer, failure, self.last_request = result.get(timeout=max(0.0, deadline - monotonic()))
        except Empty:
            self.last_request = {"api_error": "decision_timeout"}
            raise DecisionTimeout("Werewolf request exceeded its wall-clock budget") from None
        self._worker = None
        if failure is not None:
            raise failure
        return answer

    def __getattr__(self, name):
        return getattr(self._inner, name)
