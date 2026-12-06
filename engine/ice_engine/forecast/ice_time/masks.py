def intersect(legacy,revised):
    """Координаты и значения для сравнения в исходном порядке команд."""
    old={(i,k):y for i,k,y in legacy}
    new={(i,k):y for i,k,y in revised}
    return dict(LEGACY_V1=legacy,VALID_V2=revised,
                COMMON_UNCHANGED=[r for r in legacy if new.get(tuple(r[:2]))==r[-1]],
                CORRECTED_EXISTING=[r for r in revised if tuple(r[:2]) in old and old[tuple(r[:2])]!=r[-1]],
                ADDED_VALID=[r for r in revised if tuple(r[:2]) not in old])


def atomic(legacy,revised):
    out=intersect(legacy,revised)
    for name in ("COMMON_UNCHANGED","CORRECTED_EXISTING","ADDED_VALID"):
        if name=="COMMON_UNCHANGED":
            out[name]=legacy if legacy==revised else []
        elif name=="CORRECTED_EXISTING":
            out[name]=revised if legacy and revised and legacy!=revised else []
        else:
            out[name]=revised if revised and not legacy else []
    return out
