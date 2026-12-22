from __future__ import annotations

from baseten.bdn.hotload import AsyncHotLoadClient, HotLoadClient, SharedVolume


def default_open_as_context_manager(client: HotLoadClient) -> None:
    # Default fail_open=False never returns None, yet ty rejects `with SharedVolume.open(...)`
    with SharedVolume.open(client, "bdn:cache/kernels:v1", target="kernels") as vol:
        _ = vol.path


async def async_commit_cancel(client: AsyncHotLoadClient) -> None:
    # AsyncHotLoadClient.commit docstring says "See HotLoadClient.commit" which documents cancel
    await client.commit("vol_123", cancel=lambda: False)
