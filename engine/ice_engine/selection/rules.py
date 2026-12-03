from ice_engine.recovery.rules import nonnegative

METRICS=("sog","goals")
REVIEWED="COHERENT_RECOVERED"
SENSITIVE="PROTOCOL_PRIORITY_UNRESOLVED"


def merge(event, protocol, *, scope="regulation", proof=None, lower=None, upper=None):
    """Значения каждого канала сохраняются до отбора и при конфликте."""
    if scope!="regulation" or any(v is not None and not nonnegative(v) for v in (event,protocol,lower,upper)):
        raise ValueError("INVALID_FACT_SCOPE_OR_NUMBER")
    if lower is not None and upper is not None and lower>upper:
        raise ValueError("INVALID_FACT_INTERVAL")
    if proof is not None:
        value,source=proof
        if not nonnegative(value) or not source:
            raise ValueError("INVALID_ATTESTED_VALUE")
        return value,"ATTESTED",value,source
    if event is not None and protocol is not None:
        if event==protocol:
            return event,"AGREE",event,"TWO_COMPATIBLE_LOCAL_CHANNELS"
        return None,"CONFLICT",protocol,"UNRESOLVED_COMPARABLE_CHANNELS"
    if event is not None:
        return event,"EVENT_ONLY",event,"ONLY_EVENT_CHANNEL_PROVES_REGULATION"
    if protocol is not None:
        return protocol,"PROTOCOL_ONLY",protocol,"ONLY_PROTOCOL_CHANNEL_PROVES_REGULATION"
    if lower is not None or upper is not None:
        return None,"INTERVAL",None,"COUNT_INTERVAL_ONLY"
    return None,"UNKNOWN",None,"NO_ELIGIBLE_CHANNEL"


def joint_sog_goals(counts):
    s,g=counts["sog"],counts["goals"]
    primary_invalid=s[0] is not None and g[0] is not None and g[0]>s[0]
    sensitive_invalid=s[2] is not None and g[2] is not None and g[2]>s[2]
    if primary_invalid or sensitive_invalid:
        for metric,old in counts.items():
            counts[metric]=(None if primary_invalid else old[0],
                            "CONFLICT" if primary_invalid else old[1],
                            None if sensitive_invalid or primary_invalid else old[2],
                            "JOINT_GOALS_EXCEED_SOG" if primary_invalid else old[3])
    return primary_invalid


def keeper_replacement(goalie,completed,bounded_duration,roster_covered):
    times=goalie["times"]
    n=sum(t>0 for t in times)
    if not goalie["time_covered"] or not completed or bounded_duration is None or not times or sum(times)>bounded_duration:
        return None
    if n>1:
        return 1
    return 0 if n==1 and roster_covered and len(times)==goalie["n"] else None
