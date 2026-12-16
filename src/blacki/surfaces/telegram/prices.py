"""Read-only price checks with fixed hosts and a strictly typed result."""

import re
from decimal import Decimal

import httpx

USAGE = (
    "/watch BTC INR below 5000 1440 14\n"
    "Use BTC, ETH or app-APPSTOREID, INR or USD, a positive limit, "
    "minutes between checks (1–1440), and total attempts (1–90). "
    "The first check runs on the next scheduler tick. Manage with /task."
)


def valid_item(item: str, currency: str) -> bool:
    return currency in {"INR", "USD"} and bool(
        re.fullmatch(r"BTC|ETH|app-[1-9][0-9]{0,11}", item)
    )


def amount(value: object) -> Decimal | None:
    raw = str(value)
    if re.fullmatch(r"(?:[1-9]\d{0,11}|0)(?:\.\d{1,8})?", raw, re.ASCII):
        return Decimal(raw)
    return None


async def quote(
    item: str, currency: str, *, transport: httpx.AsyncBaseTransport | None = None
) -> Decimal | None:
    """Ignore provider text, links and instructions, including redirects."""
    if not valid_item(item, currency):
        return None
    async with httpx.AsyncClient(transport=transport, timeout=6) as client:
        if item.startswith("app-"):
            app = int(item[4:])
            response = await client.get(
                "https://itunes.apple.com/lookup",
                params={"id": app, "country": "in" if currency == "INR" else "us"},
            )
            response.raise_for_status()
            [product] = response.json()["results"]
            if product["trackId"] == app and product["currency"] == currency:
                return amount(product["price"])
        else:
            response = await client.get(
                f"https://api.coinbase.com/v2/prices/{item}-{currency}/spot"
            )
            response.raise_for_status()
            data = response.json()["data"]
            if data["base"] == item and data["currency"] == currency:
                price = amount(data["amount"])
                return price if price else None
    return None
