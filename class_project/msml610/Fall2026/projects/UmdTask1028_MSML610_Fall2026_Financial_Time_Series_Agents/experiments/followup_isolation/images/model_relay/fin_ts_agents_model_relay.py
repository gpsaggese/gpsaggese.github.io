#!/usr/bin/env python
"""
Relay TCP port 11436 to the record-only proxy of the host, and nothing else.

It runs in the sidecar `model_relay` of the follow-up task environment: the
agent container reaches only this relay, under the name `host.docker.internal`,
and the relay reaches the host through the `/etc/hosts` entry that Docker writes
from `extra_hosts: host.docker.internal:host-gateway`.

Usage:
> python3 fin_ts_agents_model_relay.py

Import as:

import fin_ts_agents_model_relay as fitamore
"""

import asyncio
import logging

_LOG = logging.getLogger(__name__)

_PORT = 11436
_UPSTREAM = ("host.docker.internal", 11436)


async def _pipe(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    """
    Copy bytes from `reader` to `writer` until the end of the stream.
    """
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    finally:
        writer.close()


async def _handle(
    client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter
) -> None:
    """
    Connect one client to the upstream proxy and copy both directions.
    """
    up_reader, up_writer = await asyncio.open_connection(*_UPSTREAM)
    await asyncio.gather(
        _pipe(client_reader, up_writer), _pipe(up_reader, client_writer)
    )


async def _serve() -> None:
    """
    Listen on all interfaces of the sidecar, port 11436 only.
    """
    server = await asyncio.start_server(_handle, "0.0.0.0", _PORT)
    _LOG.info("Relaying :%s to %s:%s", _PORT, *_UPSTREAM)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level="INFO", format="%(asctime)s %(message)s")
    asyncio.run(_serve())
