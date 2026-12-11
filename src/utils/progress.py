import sys
import threading
import time

from tqdm import tqdm

_BAR_FORMAT = (
    "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} est. "
    "[{elapsed}<{remaining}, {rate_fmt}]{postfix}"
)


def build_with_progress(sampler, description: str = "heat kernel", config_line: str | None = None):
    result = {}
    error = {}

    def run_build() -> None:
        try:
            result["kernel"] = sampler.build()
        except Exception as exc:
            error["exc"] = exc

    if config_line:
        print(config_line)

    thread = threading.Thread(target=run_build, daemon=True)
    thread.start()

    progress_bar = None
    try:
        while thread.is_alive():
            total = sampler.total_ops
            if total > 0 and progress_bar is None:
                progress_bar = tqdm(
                    total=total,
                    desc=description,
                    unit="op",
                    unit_scale=True,
                    smoothing=0.05,
                    bar_format=_BAR_FORMAT,
                )
            if progress_bar is not None:
                if total != progress_bar.total:
                    progress_bar.total = total
                delta = sampler.completed_ops - progress_bar.n
                if delta > 0:
                    progress_bar.update(delta)
                progress_bar.set_postfix_str(sampler.progress_postfix(), refresh=False)
            time.sleep(0.2)
    except KeyboardInterrupt:
        if progress_bar is not None:
            progress_bar.close()
        print("\nKernel build interrupted.", file=sys.stderr)
        raise
    thread.join()

    if progress_bar is not None:
        delta = sampler.completed_ops - progress_bar.n
        if delta > 0:
            progress_bar.update(delta)
        progress_bar.total = sampler.total_ops
        progress_bar.refresh()
        progress_bar.close()

    if "exc" in error:
        raise error["exc"]
    return result["kernel"]
