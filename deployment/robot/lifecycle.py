"""Signal handling helpers for orderly resource cleanup, not normal execution."""

from contextlib import contextmanager
import signal
import sys
import threading


@contextmanager
def defer_sigint():
    """Ignore repeated Ctrl-C during cleanup and restore the prior handler.

    Main-thread scopes report an interrupt at most once, including nested
    scopes. Interrupts are not replayed on exit: cleanup must finish before the
    original shutdown exception can propagate. Worker threads leave process
    signal handlers untouched.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    previous_handler = signal.getsignal(signal.SIGINT)
    if getattr(previous_handler, "_defers_sigint", False):
        yield
        return

    reported = False

    def report_interrupt(signum, frame):
        nonlocal reported
        if not reported:
            reported = True
            print("Shutdown in progress; waiting for cleanup (Ctrl-C deferred).",
                  file=sys.stderr, flush=True)

    report_interrupt._defers_sigint = True
    signal.signal(signal.SIGINT, report_interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous_handler)
