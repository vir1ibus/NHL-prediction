from .rules import REVIEWED, SENSITIVE

EVENT="EVENT_REVIEWED_R2"
PROTOCOL="PROTOCOL_RECOVERED_R2"
MODES=(EVENT,PROTOCOL,REVIEWED,SENSITIVE)


def player_point(a,m,mode):
    if mode==EVENT:
        return a["event"][m][0]
    if mode==PROTOCOL:
        return a["protocol"][m][0]
    return a["counts"][m][2 if mode==SENSITIVE else 0]


def team_point(a,m,mode):
    if mode==EVENT:
        return a["event_counts"][m][0]
    if mode==PROTOCOL:
        return a["protocol_counts"][m][0]
    return a["counts"][m][2 if mode==SENSITIVE else 0]
