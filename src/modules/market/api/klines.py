import threading
import time
from concurrent.futures import ThreadPoolExecutor
from fastapi import APIRouter
from datetime import datetime

from pydantic import BaseModel, Field

from src.platform.markets.scope import active_scope, require_enabled
from src.platform.marketdata.collectors.kline_collector import KlineCollector
from src.platform.marketdata.models import MarketCode
from src.web.errors import api_error

router = APIRouter()


class KlineItem(BaseModel):
    symbol: str = Field(..., description="股票代码")
    market: str = Field(..., description="市场: CN/HK/US")
    days: int | None = Field(default=60, description="K线天数")
    interval: str | None = Field(default="1d", description="周期: 1d/1w/1m")


class KlineBatchRequest(BaseModel):
    items: list[KlineItem]


class KlineSummaryItem(BaseModel):
    symbol: str = Field(..., description="股票代码")
    market: str = Field(..., description="市场: CN/HK/US")


class KlineSummaryBatchRequest(BaseModel):
    items: list[KlineSummaryItem]


def _parse_market(market: str) -> MarketCode:
    try:
        return MarketCode(market)
    except ValueError:
        raise api_error(400, "market_unsupported", f"不支持的市场: {market}")


def _serialize_klines(klines) -> list[dict]:
    return [
        {
            "date": k.date,
            "open": k.open,
            "close": k.close,
            "high": k.high,
            "low": k.low,
            "volume": k.volume,
        }
        for k in klines
    ]


def _aggregate_klines(klines, interval: str) -> list:
    """Aggregate daily klines to week/month."""

    iv = (interval or "1d").lower()
    if iv in ("1d", "day", "d"):
        return klines
    if iv not in ("1w", "1m", "week", "month", "w", "m"):
        return klines

    parsed = []
    for k in klines or []:
        try:
            dt = datetime.strptime(k.date, "%Y-%m-%d")
        except Exception:
            continue
        parsed.append((dt, k))

    parsed.sort(key=lambda x: x[0])
    buckets: dict[str, list] = {}
    for dt, k in parsed:
        if iv in ("1w", "week", "w"):
            y, w, _ = dt.isocalendar()
            key = f"{y:04d}-W{w:02d}"
        else:
            key = f"{dt.year:04d}-{dt.month:02d}"
        buckets.setdefault(key, []).append((dt, k))

    out = []
    for _, items in buckets.items():
        items.sort(key=lambda x: x[0])
        first = items[0][1]
        last = items[-1][1]
        high = max(it[1].high for it in items)
        low = min(it[1].low for it in items)
        vol = sum(it[1].volume for it in items)
        out.append(
            type(first)(
                date=items[-1][0].strftime("%Y-%m-%d"),
                open=first.open,
                close=last.close,
                high=high,
                low=low,
                volume=vol,
            )
        )
    out.sort(key=lambda k: k.date)
    return out


@router.get("/{symbol}")
def get_klines(symbol: str, market: str = "CN", days: int = 60, interval: str = "1d"):
    """获取单只股票K线数据"""
    market_code = _parse_market(require_enabled(active_scope(), market))
    collector = KlineCollector(market_code)
    klines = collector.get_klines(symbol, days=days)
    klines = _aggregate_klines(klines, interval)
    return {
        "symbol": symbol,
        "market": market_code.value,
        "days": days,
        "interval": interval,
        "klines": _serialize_klines(klines),
    }


@router.post("/batch")
def get_klines_batch(payload: KlineBatchRequest):
    """批量获取K线数据"""
    if not payload.items:
        return []

    scope = active_scope()
    keys = [(item.symbol, _parse_market(item.market), item.days or 60, item.interval or "1d")
            for item in payload.items]
    def load_one(key):
        symbol, market, days, interval = key
        if not scope.contains(market.value):
            return {"symbol": symbol, "market": market.value, "klines": [], "error_code": "market_disabled"}
        klines = KlineCollector(market).get_klines(symbol, days=days)
        return {
            "symbol": symbol, "market": market.value, "days": days, "interval": interval,
            "klines": _serialize_klines(_aggregate_klines(klines, interval)),
        }
    unique = list(dict.fromkeys(keys))
    with ThreadPoolExecutor(max_workers=min(5, len(unique))) as pool:
        rows = dict(zip(unique, pool.map(load_one, unique)))
    return [rows[key] for key in keys]


@router.get("/{symbol}/summary")
def get_kline_summary(symbol: str, market: str = "CN"):
    """获取单只股票K线摘要"""
    market_code = _parse_market(require_enabled(active_scope(), market))
    collector = KlineCollector(market_code)
    summary = collector.get_kline_summary(symbol)
    return {
        "symbol": symbol,
        "market": market_code.value,
        "summary": summary,
    }


@router.post("/summary/batch")
def get_kline_summary_batch(payload: KlineSummaryBatchRequest):
    """批量获取K线摘要"""
    if not payload.items:
        return []

    scope = active_scope()
    market_codes = [_parse_market(item.market) for item in payload.items]

    def load_one(symbol: str, market_code: MarketCode):
        if not scope.contains(market_code.value):
            return {"symbol": symbol, "market": market_code.value, "summary": None, "error_code": "market_disabled"}
        try:
            summary = KlineCollector(market_code).get_kline_summary(symbol)
        except Exception as exc:
            summary = {"error": str(exc)}
        return {
            "symbol": symbol,
            "market": market_code.value,
            "summary": summary,
        }

    # 与前端原先的并发上限保持一致，减少批量接口对数据源的瞬时压力。
    keys = [(item.symbol, market) for item, market in zip(payload.items, market_codes)]
    unique_keys = list(dict.fromkeys(keys))
    with ThreadPoolExecutor(max_workers=min(5, len(unique_keys))) as executor:
        futures = {key: executor.submit(load_one, *key) for key in unique_keys}
        return [futures[key].result() for key in keys]


# ===== 缠论四态结论（日线）=====
_CHANLUN_CACHE: dict[str, tuple[float, float, dict]] = {}
_CHANLUN_LOCK = threading.Lock()
_CHANLUN_TTL = 3600  # 日线结论 1 小时内复用，避免重复拉K线重算
_CHANLUN_FAIL_TTL = 60  # 失败只短缓存，避免一次数据源抖动锁死 1 小时
_CHANLUN_FETCH_TIMEOUT = 25  # 单只拉K线硬超时，防数据源挂死拖住整个请求


def _chanlun_one(symbol: str, market_code: MarketCode) -> dict:
    from src.modules.market.chanlun import chanlun_verdict

    key = f"{market_code.value}:{symbol}"
    now = time.time()
    with _CHANLUN_LOCK:
        hit = _CHANLUN_CACHE.get(key)
        if hit and now - hit[0] < hit[1]:
            return hit[2]
    bars: list[dict] = []
    note = "K线数据暂不可用"
    try:
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            future = pool.submit(
                KlineCollector(market_code).get_klines, symbol, days=320
            )
            bars = _serialize_klines(future.result(timeout=_CHANLUN_FETCH_TIMEOUT))
        finally:
            # wait=False：超时后不陪挂死的取数线程一起等，请求先返回
            pool.shutdown(wait=False, cancel_futures=True)
    except TimeoutError:
        note = "K线拉取超时"
    except Exception as exc:
        note = f"K线拉取失败: {exc}"
    verdict = chanlun_verdict(bars) if bars else {
        "state": "等待", "support": None, "resistance": None,
        "note": note, "asof": None,
    }
    result = {"symbol": symbol, "market": market_code.value, **verdict}
    ttl = _CHANLUN_TTL if bars else _CHANLUN_FAIL_TTL
    with _CHANLUN_LOCK:
        _CHANLUN_CACHE[key] = (now, ttl, result)
    return result


@router.get("/{symbol}/chanlun")
def get_chanlun(symbol: str, market: str = "CN"):
    """单只标的缠论四态结论 + 关键价位（日线）。"""
    market_code = _parse_market(require_enabled(active_scope(), market))
    return _chanlun_one(symbol, market_code)


@router.post("/chanlun/batch")
def get_chanlun_batch(payload: KlineSummaryBatchRequest):
    """批量缠论结论，供持仓表格异步加载。"""
    if not payload.items:
        return []
    scope = active_scope()
    keys = [(item.symbol, _parse_market(item.market)) for item in payload.items]

    def load_one(symbol: str, market_code: MarketCode):
        if not scope.contains(market_code.value):
            return {"symbol": symbol, "market": market_code.value, "state": "等待",
                    "support": None, "resistance": None, "note": "市场未启用",
                    "error_code": "market_disabled"}
        try:
            return _chanlun_one(symbol, market_code)
        except Exception as exc:
            return {"symbol": symbol, "market": market_code.value, "state": "等待",
                    "support": None, "resistance": None, "note": f"计算失败: {exc}"}

    unique_keys = list(dict.fromkeys(keys))
    with ThreadPoolExecutor(max_workers=min(5, len(unique_keys))) as executor:
        futures = {key: executor.submit(load_one, *key) for key in unique_keys}
        return [futures[key].result() for key in keys]
