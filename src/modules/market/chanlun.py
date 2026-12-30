"""缠论四态判定（日线，简化版）。

移植自用户自有缠论工具的判定规则（makeVerdict）：包含处理 -> 分型 -> 笔 ->
中枢 -> 一二三类买卖点（MACD 面积背驰）-> 四态结论
（买入候选 / 持有 / 卖出减仓 / 等待）+ 关键支撑/压力位。
输入为日K列表（dict: date/open/high/low/close），纯计算、无网络。
"""
from __future__ import annotations


def _merge_bars(bars: list[dict]) -> list[dict]:
    """K线包含处理。"""
    merged: list[dict] = []
    for bar in bars:
        cur = {"date": bar["date"], "high": float(bar["high"]), "low": float(bar["low"])}
        if not merged:
            merged.append(cur)
            continue
        prev = merged[-1]
        included = (cur["high"] >= prev["high"] and cur["low"] <= prev["low"]) or (
            cur["high"] <= prev["high"] and cur["low"] >= prev["low"]
        )
        if not included:
            merged.append(cur)
            continue
        up = len(merged) < 2 or prev["high"] >= merged[-2]["high"]
        if up:
            prev["high"] = max(prev["high"], cur["high"])
            prev["low"] = max(prev["low"], cur["low"])
        else:
            prev["high"] = min(prev["high"], cur["high"])
            prev["low"] = min(prev["low"], cur["low"])
        prev["date"] = cur["date"]
    return merged


def _fractals(merged: list[dict]) -> list[dict]:
    """顶/底分型，返回 [{idx, kind: top|bottom, price, date}]。"""
    out = []
    for i in range(1, len(merged) - 1):
        a, b, c = merged[i - 1], merged[i], merged[i + 1]
        if b["high"] > a["high"] and b["high"] > c["high"] and b["low"] > a["low"] and b["low"] > c["low"]:
            out.append({"idx": i, "kind": "top", "price": b["high"], "date": b["date"]})
        elif b["low"] < a["low"] and b["low"] < c["low"] and b["high"] < a["high"] and b["high"] < c["high"]:
            out.append({"idx": i, "kind": "bottom", "price": b["low"], "date": b["date"]})
    return out


def _bis(merged: list[dict]) -> list[dict]:
    """笔：分型交替、间隔>=4根合并K线、同类取极值。末笔未确认。"""
    points: list[dict] = []
    for fx in _fractals(merged):
        if not points:
            points.append(fx)
            continue
        last = points[-1]
        if fx["kind"] == last["kind"]:
            if (fx["kind"] == "top" and fx["price"] >= last["price"]) or (
                fx["kind"] == "bottom" and fx["price"] <= last["price"]
            ):
                points[-1] = fx
        elif fx["idx"] - last["idx"] >= 4:
            points.append(fx)
    bis = []
    for a, b in zip(points, points[1:]):
        bis.append({
            "dir": "UP" if b["kind"] == "top" else "DOWN",
            "begin_idx": a["idx"], "end_idx": b["idx"],
            "begin_date": a["date"], "end_date": b["date"],
            "bv": a["price"], "ev": b["price"],
            "high": max(a["price"], b["price"]), "low": min(a["price"], b["price"]),
            "sure": True,
        })
    if bis:
        bis[-1]["sure"] = False
    return bis


def _zhongshu(bis: list[dict]) -> list[dict]:
    """中枢：连续三笔重叠区间 [zd, zg]，延伸合并。"""
    zs_list = []
    i = 0
    while i + 2 < len(bis):
        trio = bis[i:i + 3]
        zd = max(b["low"] for b in trio)
        zg = min(b["high"] for b in trio)
        # 过窄的重叠（<1%）是偶然交叉，不构成有效中枢
        if zd >= zg or (zg - zd) / zd < 0.01:
            i += 1
            continue
        j = i + 3
        gg = max(b["high"] for b in trio)
        dd = min(b["low"] for b in trio)
        while j < len(bis) and bis[j]["low"] < zg and bis[j]["high"] > zd:
            gg = max(gg, bis[j]["high"])
            dd = min(dd, bis[j]["low"])
            j += 1
        zs_list.append({"zd": zd, "zg": zg, "gg": gg, "dd": dd,
                        "begin_bi": i, "end_bi": j - 1, "bi_n": j - i})
        i = j
    return zs_list


def _macd_hist(closes: list[float]) -> list[float]:
    def ema(values, n):
        k = 2 / (n + 1)
        out = [values[0]]
        for v in values[1:]:
            out.append(out[-1] + k * (v - out[-1]))
        return out
    fast, slow = ema(closes, 12), ema(closes, 26)
    dif = [f - s for f, s in zip(fast, slow)]
    dea = ema(dif, 9)
    return [2 * (d - e) for d, e in zip(dif, dea)]


def _bi_area(hist: list[float], merged: list[dict], bars: list[dict], bi: dict) -> float:
    """笔区间 MACD 柱面积（按合并K线日期映射回原始K线）。"""
    date_to_i = {b["date"]: i for i, b in enumerate(bars)}
    start = date_to_i.get(merged[bi["begin_idx"]]["date"], 0)
    end = date_to_i.get(merged[bi["end_idx"]]["date"], len(bars) - 1)
    return sum(abs(h) for h in hist[start:end + 1])


def _buy_sell_points(bis, zs_list, hist, merged, bars) -> list[dict]:
    """一二三类买卖点（简化）。返回 [{bs, type, date, px, sure}]。"""
    points = []
    if len(bis) < 3:
        return points
    # 一买/一卖：同向笔创新极值且 MACD 面积比 < 0.85（背驰）
    for i in range(2, len(bis)):
        cur, prev = bis[i], bis[i - 2]
        if cur["dir"] != prev["dir"]:
            continue
        area_cur = _bi_area(hist, merged, bars, cur)
        area_prev = _bi_area(hist, merged, bars, prev)
        if area_prev <= 0:
            continue
        ratio = area_cur / area_prev
        if cur["dir"] == "DOWN" and cur["ev"] < prev["ev"] and ratio < 0.85:
            points.append({"bs": "B", "type": "1", "date": cur["end_date"],
                           "px": cur["ev"], "sure": cur["sure"], "bi": i})
        if cur["dir"] == "UP" and cur["ev"] > prev["ev"] and ratio < 0.85:
            points.append({"bs": "S", "type": "1", "date": cur["end_date"],
                           "px": cur["ev"], "sure": cur["sure"], "bi": i})
    # 二买/二卖：一买后向上笔、再向下笔不破一买低点（镜像为二卖）
    for p in list(points):
        i = p["bi"]
        if i + 2 >= len(bis):
            continue
        pullback = bis[i + 2]
        if p["bs"] == "B" and pullback["dir"] == "DOWN" and pullback["ev"] > p["px"]:
            points.append({"bs": "B", "type": "2", "date": pullback["end_date"],
                           "px": pullback["ev"], "sure": pullback["sure"], "bi": i + 2})
        if p["bs"] == "S" and pullback["dir"] == "UP" and pullback["ev"] < p["px"]:
            points.append({"bs": "S", "type": "2", "date": pullback["end_date"],
                           "px": pullback["ev"], "sure": pullback["sure"], "bi": i + 2})
    # 三买/三卖：离开中枢后回抽不回中枢
    for zs in zs_list:
        for i in range(zs["end_bi"] + 1, min(zs["end_bi"] + 4, len(bis))):
            bi = bis[i]
            if bi["dir"] == "DOWN" and bi["ev"] > zs["zg"] and bis[i - 1]["ev"] > zs["zg"]:
                points.append({"bs": "B", "type": "3", "date": bi["end_date"],
                               "px": bi["ev"], "sure": bi["sure"], "bi": i})
                break
            if bi["dir"] == "UP" and bi["ev"] < zs["zd"] and bis[i - 1]["ev"] < zs["zd"]:
                points.append({"bs": "S", "type": "3", "date": bi["end_date"],
                               "px": bi["ev"], "sure": bi["sure"], "bi": i})
                break
    points.sort(key=lambda p: p["date"])
    return points


def _r3(x):
    return round(x, 3) if x is not None else None


def chanlun_verdict(bars: list[dict]) -> dict:
    """输入日K（升序），输出四态结论 + 关键价位。"""
    bars = [b for b in bars if b.get("close") is not None]
    if len(bars) < 40:
        return {"state": "等待", "support": None, "resistance": None,
                "note": "日K数据不足40根，结构要素不足", "asof": bars[-1]["date"] if bars else None}
    closes = [float(b["close"]) for b in bars]
    last_close = closes[-1]
    merged = _merge_bars(bars)
    bis = _bis(merged)
    zs_list = _zhongshu(bis)
    hist = _macd_hist(closes)
    points = _buy_sell_points(bis, zs_list, hist, merged, bars)

    zs = zs_list[-1] if zs_list else None
    pos = None
    if zs:
        pos = "above" if last_close > zs["zg"] else "below" if last_close < zs["zd"] else "in"
    bi_dir = bis[-1]["dir"] if bis else None
    recent_dates = {b["date"] for b in bars[-2:]}
    fresh = [p for p in points if p["date"] in recent_dates]
    buys = [p for p in fresh if p["bs"] == "B"]
    sells = [p for p in fresh if p["bs"] == "S"]

    support = _r3(zs["zd"]) if zs else None
    resistance = _r3(zs["zg"]) if zs else None
    if pos == "above" and zs:
        resistance = _r3(zs["gg"]) if zs["gg"] > last_close else None
    if pos == "below" and zs:
        support = _r3(zs["dd"]) if zs["dd"] < last_close else None

    if sells:
        state = "卖出减仓"
        note = f"出现{','.join(p['type'] for p in sells)}类卖点，按缠论规则减仓或离场"
        support = _r3(zs["dd"]) if zs else support
    elif buys:
        state = "买入候选"
        sure = all(p["sure"] for p in buys)
        note = f"出现{','.join(p['type'] for p in buys)}类买点{'（已确认）' if sure else '（未确认）'}，跌破失效价认错"
        support = _r3(min(p["px"] for p in buys))
    elif pos == "above":
        state = "持有"
        support = _r3(zs["zg"])
        # 末笔未确认且现价已从笔终点大幅回撤，笔方向可能反转
        retraced = bis and bi_dir == "UP" and last_close < bis[-1]["ev"] * 0.97
        note = ("中枢上方但现价已从最近笔高点回撤超3%，持有警惕，止损设中枢上沿" if retraced
                else "中枢上方且笔向上，持有，止损设中枢上沿" if bi_dir == "UP"
                else "中枢上方但最近一笔向下，持有但收紧止损至中枢上沿")
    elif pos == "in":
        state = "等待"
        note = "中枢内震荡，等方向选择；站上上沿转看多，跌破下沿转看空"
    elif bi_dir == "DOWN":
        state = "等待"
        note = "中枢下方弱势结构，反弹到中枢下沿附近减仓，不接下落中的刀"
        resistance = _r3(zs["zd"]) if zs else resistance
    else:
        state = "等待"
        note = "下跌后的反抽，能否收复中枢下沿是关键，反抽无力则减仓"
        resistance = _r3(zs["zd"]) if zs else resistance

    return {
        "state": state,
        "support": support,
        "resistance": resistance,
        "note": note,
        "asof": bars[-1]["date"],
        "last_close": _r3(last_close),
        "zs": {"zd": _r3(zs["zd"]), "zg": _r3(zs["zg"])} if zs else None,
        "bi_dir": bi_dir,
        "fresh_points": [{"bs": p["bs"], "type": p["type"], "date": p["date"]} for p in fresh],
    }
