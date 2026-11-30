"""Relay host-loopback annotators into a private Corral Docker mount."""

from __future__ import annotations

import argparse
import asyncio
import signal
import sys
from contextlib import AsyncExitStack, suppress
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory


async def copy_stream(reader, writer):
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()
    if writer.can_write_eof():
        writer.write_eof()


async def relay(reader, writer, *, port):
    upstream = None
    try:
        peer, upstream = await asyncio.open_connection("127.0.0.1", port)
        await asyncio.gather(copy_stream(reader, upstream), copy_stream(peer, writer))
    except OSError:
        # Closing the socket leaves retry and timeout handling to the annotator.
        pass
    finally:
        for stream in (writer, upstream):
            if stream is not None:
                stream.close()
                with suppress(OSError):
                    await stream.wait_closed()


async def serve(ports):
    stop = asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
    with TemporaryDirectory(prefix="corral-annotation-") as directory:
        async with AsyncExitStack() as servers:
            for port in ports:
                socket_path = Path(directory) / f"annotation-{port}.sock"
                server = await asyncio.start_unix_server(
                    partial(relay, port=port), path=socket_path
                )
                await servers.enter_async_context(server)
            sys.stdout.write(f"{directory}\n")
            sys.stdout.flush()
            await stop.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port",
        action="append",
        type=int,
        help="Host port (defaults to 8781 and 8790)",
    )
    args = parser.parse_args()
    ports = tuple(dict.fromkeys(args.port or (8781, 8790)))
    if any(not 1 <= port <= 65535 for port in ports):
        parser.error("ports must be between 1 and 65535")
    with suppress(KeyboardInterrupt):
        asyncio.run(serve(ports))


if __name__ == "__main__":
    main()
