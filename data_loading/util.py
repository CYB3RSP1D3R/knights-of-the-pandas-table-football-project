import os


# Use with these functions from floodlight.io.dfl
# info = xml("matchinformation")
# positions, possession, ballstatus, teamsheets, pitch = read_position_data_xml(xml("positions_raw"), info)
# events, _, _ = read_event_data_xml(xml("events_raw"), info)

# return positions, possession, ballstatus, teamsheets, pitch, events
def xml(kind: str, match: str, data_folder: os.PathLike):
    for folder, _, names in os.walk(data_folder):
        for name in names:
            if match in name and kind in name:
                return os.path.join(folder, name)
    raise FileNotFoundError(f"No {kind} file for {match} in {data_folder}")
