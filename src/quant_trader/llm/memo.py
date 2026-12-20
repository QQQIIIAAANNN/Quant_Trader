def write(path, day, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {day} 持股與候選備忘", ""]
    for r in rows:
        lines.extend(
            [
                f"## {r['symbol']} · {r['sleeve']}",
                "",
                f"理由 `{r['thesis']}`，預期持有 {r['horizon_days']} 個交易日。",
                f"到期或 `{r['invalidation']}` 成立時退出。狀態 {r['status']}。",
                f"複核 {r['verdict']}（{r['reason_code']}），近 72 小時相關事件 {r['count']} 筆。",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")
