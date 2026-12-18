# Generator

`generate_grid_scenario.py` can generate NxM grid road network with traffic flows. 

### Quick Start

To generate a 3x4 grid road network

```
python generate_grid_scenario.py 3 4 
```

To generate a 3x4 grid road network with 2 straight lanes and with a predefined working traffic light plan

```
python generate_grid_scenario.py 3 4 --numStraightLanes 2 --tlPlan
```

### Other arguments
- `--rowDistance`: int, default=300, distance between consecutive intersections of each row (East-West Roads
- `--columnDistance`: int, default=300, distance between consecutive intersections of each column (South-North Roads
- `--intersectionWidth`: int, default=30
- `--numLeftLanes`: int, default=1
- `--numStraightLanes`: int, default=1
- `--numRightLanes`: int, default=1
- `--laneMaxSpeed`: int, default=16.67, meters/second
- `--vehLen`: float, default=5.0, meters
- `--vehWidth`: float, default=2.0, meters
- `--vehMaxPosAcc`: float, default=2.0
- `--vehMaxNegAcc`: float, default=4.5
- `--vehUsualPosAcc`: float, default=2.0
- `--vehUsualNegAcc`: float, default=4.5
- `--vehMinGap`: float, default=2.5
- `--vehMaxSpeed`: float, default=16.67
- `--vehHeadwayTime`: float, default=1.5
- `--dir`: str, default="./"
- `--roadnetFile`: str, generated road network file
- `--turn`: if specified, generate turning flows instead of straight flows
- `--tlPlan`: if specified, generate working predefined traffic signal plan instead of plans with default orders
- `--interval`: float, default=2.0, time (seconds) between each vehicle for each flow
- `--flowFile`: str, generated flow file

### Options from a JSON file

`generate_grid_scenario.py` takes `--config file.json`: a JSON object whose keys are the option
names, without `--`. Priority: **built-in defaults < JSON < command-line flags**,
so a flag given on the command line wins over the same key in the file.
True/false options also have a `--no-` form (`--no-tlPlan`, `--no-turn`)
to switch off a `true` set in the JSON.

```json
{ "rowNum": 3, "colNum": 3, "dir": "../../examples/my_grid",
  "roadnetFile": "roadnet.json", "flowFile": "flow.json", "tlPlan": true }
```

```
python generate_grid_scenario.py --config grid.json             # all from the JSON
python generate_grid_scenario.py --config grid.json --turn      # JSON + turning flows
python generate_grid_scenario.py 4 4 --config grid.json         # 4x4 instead of 3x3
```

### Python

Import from the package `tools.generators` (with `cityflow/` on `sys.path`):

```python
from tools.generators.generate_grid_scenario import generate_grid_scenario, generate_roadnet
from tools.generators.generate_config import gen_config

# Same arguments as the command line, in snake_case; returns both paths.
roadnet_path, flow_path = generate_grid_scenario(3, 4, "out/", "roadnet.json", "flow.json", tl_plan=True)

# Older call kept for the experiments: creates the folder, tl_plan on by default,
# writes flow.json next to the roadnet and returns the roadnet path.
roadnet_path = generate_roadnet(3, 4, "out/")

# CityFlow config for those files; replays go to out/render/.
gen_config("out/", "config.json", "roadnet.json", "flow.json")
```
