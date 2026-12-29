"""Print how well the B-43 aircraft list agrees with the FAA Registry."""

from collections import Counter
from pathlib import Path

from aerolex.fleet.b43 import load_b43
from aerolex.fleet.crosscheck import CheckStatus, check_aircraft
from aerolex.fleet.registry import load_registry

fleet = load_b43(Path("data/raw/b43/2025/T_F41SCHEDULE_B43.csv")).aircraft
tails = {item.value.tail_number for item in fleet if item.value.tail_number}
registry = load_registry(Path("data/raw/faa_registry/ReleasableAircraft.zip"), tails)
checked = [check_aircraft(item, registry) for item in fleet]

print("All aircraft: ", dict(Counter(item.status.value for item in checked)))
family = [item for item in checked if item.reported.value.model.model]
print("737-8 family: ", dict(Counter(item.status.value for item in family)))
for item in checked:
    if item.status is CheckStatus.CONFLICT:
        aircraft = item.reported.value
        print(f"  {aircraft.tail_number}  {aircraft.carrier_name}: {'; '.join(item.problems)}")
        