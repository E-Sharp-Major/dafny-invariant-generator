def format_duration(seconds: float) -> str:
    """A duration in a short readable form, such as 4.2 s, 11 min 32 s or 1 h 02 min"""
    if seconds < 60:
        return f"{seconds:.1f} s"
    whole = int(round(seconds))
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes:02d} min"
    return f"{minutes} min {secs:02d} s"
