"""Run a program as long as the one that started this is there.

Epistegraph starts a model server through this file and holds the other end of its stdin. When
Epistegraph ends, also when it is killed, the pipe closes and the server is ended too.
"""

import os
import subprocess
import sys
import threading


def main(command: list[str]) -> int:
    server = subprocess.Popen(command, stdin=subprocess.DEVNULL)

    def watch() -> None:
        while os.read(0, 1024):
            pass
        server.terminate()
        try:
            server.wait(5)
        except subprocess.TimeoutExpired:
            server.kill()

    threading.Thread(target=watch, daemon=True).start()
    return server.wait()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
