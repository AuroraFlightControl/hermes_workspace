from datetime import datetime
import time, logging, sys

class ColoredFormatter(logging.Formatter):

    COLORS = {
        "DEBUG": "\033[90m",
        "INFO": "\033[92m",
        "WARNING": "\033[93m",
        "ERROR": "\033[91m",
        "CRITICAL": "\033[1;91m"
    }

    RESET = "\033[0m"

    def format(self, record):
        color = self.COLORS.get(record.levelname, self.RESET)

        # Format the complete message first
        message = record.getMessage()

        # Only display severity once, at the beginning
        return (
            f"{color}{record.levelname}:{self.RESET} "
            f"{message.replace(chr(10), chr(10) + '       ')}"
        )


def log_simulation_start(case_name):

    logging.info(
        f"MONTE CARLO SIMULATION STARTED\n"
        f"{'=' * 45}\n"
        f"Case             : {case_name}\n"
        f"Start Time       : {datetime.now():%H:%M:%S}\n"
        f"{'=' * 45}"
    )


def log_simulation_end(start_time, num_iterations=None):

    total_time = time.monotonic_ns() - start_time

    message = (
        f"MONTE CARLO SIMULATION COMPLETED\n"
        f"{'=' * 45}\n"
        f"Total Runtime    : {total_time / 1e9:.6f} sec\n"
        f"Milliseconds     : {total_time / 1e6:.3f} ms\n"
        f"Microseconds     : {total_time / 1e3:.3f} us\n"
    )

    if num_iterations is not None and num_iterations > 0:
        message += (
            f"Iterations       : {num_iterations:,}\n"
            f"Average Runtime  : "
            f"{total_time / num_iterations / 1e6:.6f} ms\n"
        )

    message += "=" * 45

    logging.info(message)