import os
import shutil
import sys


def plain(value):
    # Untrusted file names and streamed output must not control the terminal.
    return "".join(c for c in str(value) if c.isprintable() or c in "\n\t")


def say(value="", *, color="0", end="\n"):
    text = plain(value)
    if sys.stdout.isatty() and "NO_COLOR" not in os.environ and (os.name != "nt" or os.getenv("WT_SESSION")):
        text = f"\033[{color}m{text}\033[0m"
    print(text, end=end, flush=True)


def header(label):
    width = min(76, shutil.get_terminal_size().columns - 2)
    say("\n  " + label + "  " + "-" * max(0, width - len(label) - 4), color="1;32")
