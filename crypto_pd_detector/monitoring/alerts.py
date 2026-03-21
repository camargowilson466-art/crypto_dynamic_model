"""
monitoring/alerts.py — Telegram (and optional Discord) alert sender.

Sends alerts for:
  - P&D detected (PUMP phase, high confidence)
  - Short entry triggered
  - Target hit / tranche filled
  - Stop loss hit
  - Daily P&L summary
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import aiohttp

import config
from analysis.pattern_scorer import AnalysisResult
from execution.short_executor import ShortPosition

logger = logging.getLogger(__name__)


async def send_pd_detected(session: aiohttp.ClientSession, result: AnalysisResult) -> None:
    """Alert: P&D detected entering DISTRIBUTION or DUMP phase."""
    lines = [
        "🚨 *P&D DETECTED*",
        f"Symbol: `{result.symbol}`",
        f"Phase: `{result.current_phase.name}`",
        f"P&D Score: `{result.pd_score:.0f}/100`",
        f"Confidence: `{result.overall_confidence*100:.0f}%`",
        "",
        "📊 *Signals:*",
    ]
    for sig in result.triggered_signals[:8]:
        lines.append(f"- {sig}")

    if result.recommended_action in ("SHORT_NOW", "PREPARE_SHORT") and result.entry_price:
        lines += [
            "",
            "⚡ *SHORT SETUP:*",
            f"Entry: `{result.entry_price:.6f}`",
            f"Stop: `{result.stop_loss:.6f}` (+{config.SHORT_STOP_LOSS_PCT*100:.0f}%)",
        ]
        if result.targets:
            for i, t in enumerate(result.targets, 1):
                pct = (result.entry_price - t) / result.entry_price * 100
                lines.append(f"T{i}: `{t:.6f}` (-{pct:.0f}%)")
        if result.risk_reward:
            lines.append(f"R:R: `1:{result.risk_reward:.1f}`")
        if result.position_size_pct:
            lines.append(f"Size: `{result.position_size_pct*100:.0f}% of capital`")

    await _send_telegram(session, "\n".join(lines))


async def send_short_opened(session: aiohttp.ClientSession, pos: ShortPosition) -> None:
    msg = (
        f"⚡ *SHORT OPENED*\n"
        f"Symbol: `{pos.symbol}`\n"
        f"Entry: `{pos.entry_price:.6f}`\n"
        f"Stop: `{pos.stop_loss:.6f}`\n"
        f"Targets: `{' / '.join(f'{t:.6f}' for t in pos.targets)}`\n"
        f"Size: `${pos.position_size_usd:.0f}`"
    )
    await _send_telegram(session, msg)


async def send_tranche_filled(
    session: aiohttp.ClientSession,
    symbol: str,
    tranche_index: int,
    fill_price: float,
    pnl_usd: float,
    total_pnl_usd: float,
) -> None:
    pnl_emoji = "✅" if pnl_usd >= 0 else "❌"
    msg = (
        f"{pnl_emoji} *Tranche {tranche_index}/4 Filled*\n"
        f"Symbol: `{symbol}`\n"
        f"Fill price: `{fill_price:.6f}`\n"
        f"Tranche PnL: `${pnl_usd:.2f}`\n"
        f"Total PnL so far: `${total_pnl_usd:.2f}`"
    )
    await _send_telegram(session, msg)


async def send_stop_hit(
    session: aiohttp.ClientSession,
    symbol: str,
    stop_price: float,
    loss_usd: float,
) -> None:
    msg = (
        f"🛑 *STOP LOSS HIT*\n"
        f"Symbol: `{symbol}`\n"
        f"Stop price: `{stop_price:.6f}`\n"
        f"Loss: `${loss_usd:.2f}`"
    )
    await _send_telegram(session, msg)


async def send_daily_summary(
    session: aiohttp.ClientSession,
    date_str: str,
    total_pnl_usd: float,
    total_capital: float,
    trades: int,
    wins: int,
) -> None:
    pnl_emoji = "📈" if total_pnl_usd >= 0 else "📉"
    pnl_pct = total_pnl_usd / (total_capital + 1e-9) * 100
    msg = (
        f"{pnl_emoji} *Daily P&L Summary — {date_str}*\n"
        f"Total PnL: `${total_pnl_usd:.2f}` ({pnl_pct:+.2f}%)\n"
        f"Capital: `${total_capital:.2f}`\n"
        f"Trades: `{trades}` | Wins: `{wins}` | Losses: `{trades - wins}`\n"
        f"Win rate: `{wins/(trades+1e-9)*100:.0f}%`"
    )
    await _send_telegram(session, msg)


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------

async def _send_telegram(session: aiohttp.ClientSession, text: str) -> None:
    if not config.TELEGRAM_BOT_TOKEN or not config.TELEGRAM_CHAT_ID:
        logger.debug("Telegram not configured — alert suppressed")
        return
    url = f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": config.TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "Markdown",
    }
    try:
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=10)) as r:
            if r.status != 200:
                body = await r.text()
                logger.warning("Telegram error %d: %s", r.status, body[:200])
    except Exception:
        logger.exception("Telegram send failed")


async def _send_discord(session: aiohttp.ClientSession, text: str) -> None:
    if not config.DISCORD_WEBHOOK_URL:
        return
    try:
        async with session.post(
            config.DISCORD_WEBHOOK_URL,
            json={"content": text},
            timeout=aiohttp.ClientTimeout(total=10),
        ) as r:
            if r.status not in (200, 204):
                logger.warning("Discord webhook error %d", r.status)
    except Exception:
        logger.exception("Discord send failed")
