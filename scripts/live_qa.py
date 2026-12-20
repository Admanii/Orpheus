"""Interactive live microphone QA smoke test printing snap metrics and latency."""

from __future__ import annotations

import sys
import time

from snapslide.core.config import OutputBackend, load_config
from snapslide.core.engine import SnapSlideEngine
from snapslide.core.events import ActionTriggered, AppEvent, FaultOccurred, SnapDetected


def main() -> int:
    cfg, warning = load_config()
    if warning:
        print(f"Warning: {warning}", file=sys.stderr)
    cfg = cfg.model_copy(
        update={"control": cfg.control.model_copy(update={"output_backend": OutputBackend.DRY_RUN})}
    )

    count = 0

    def on_event(ev: AppEvent) -> None:
        nonlocal count
        if isinstance(ev, SnapDetected):
            print(
                f"SNAP  conf={ev.confidence:.2f} snr={ev.metrics.snr_db:.1f}dB "
                f"onset={ev.metrics.onset_ratio:.1f}x crest={ev.metrics.crest_factor:.2f} "
                f"hf/lf={ev.metrics.hf_lf_ratio:.1f} decay={ev.metrics.decay_ms}ms "
                f"peak={ev.metrics.peak_abs:.3f}"
            )
        elif isinstance(ev, ActionTriggered):
            count += 1
            print(f"  -> #{count} {ev.action.value.upper()} (latency={ev.latency_ms:.1f} ms)")
        elif isinstance(ev, FaultOccurred):
            print(f"FAULT [{ev.component}] {ev.message}", file=sys.stderr)

    engine = SnapSlideEngine(cfg, include_rejected_logs=True)
    engine.add_listener(on_event)
    engine.start()
    print(
        "Live QA running (DRY-RUN, no keys pressed). Snap 20 times at 1m/2m/3m. Ctrl+C to finish."
    )
    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
    print(f"Done. Total dry-run actions triggered: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
