# Coldspend

**Cold chain is not a limit you breach. It is a budget you spend.**

A medicine box can stay between 2 and 8 °C for the whole trip and still age almost twice as fast as another. Coldspend counts that hidden ageing and suggests when to act.

![Coldspend page with two shipments](docs/images/page.png)

[Open the page](https://rajmodi262.github.io/coldspend/) · [Try the policy map](https://rajmodi262.github.io/coldspend/app/)

Take two 60-hour trips, one at 3.0 °C and one at 7.5 °C. Both follow the rules. The warm one ages 1.787 times faster.

## What it does

- Models how a box warms up and how the medicine ages.
- Estimates the risk for each shipment.
- Picks the cheapest useful action: wait, add ice or move it.

![Policy map: the cheapest action for every state](docs/images/app.jpg)

*The interactive policy map. Move the sliders and it solves again inside your browser.*

## What I would not hide

- **A simple model did just as well.** Gradient boosting did not beat logistic regression.
- **A textbook fix made things worse.** The recommended setting gave 71% error, and a fixed one gave 10%. The fixed one is used.
- **The app starts slowly.** The first load downloads about 30 MB of Python into your browser. After that it is quick.

## Run it

```bash
git clone https://github.com/rajmodi262/coldspend.git
cd coldspend
uv venv --python 3.12
uv pip install -e ".[dev]"
uv run pytest
```

112 tests run before each update of the page.

## How it works inside

```mermaid
flowchart LR
  W["Weather and airports"] --> P["Box temperature"]
  P --> A["Ageing used so far"]
  A --> R["Risk for each shipment"]
  R --> O["Optimizer"]
  C["Cost of each action"] --> O
  O --> D{"Cheapest action"}
  D --> N["Wait"] & I["Add ice"] & M["Move it"]
```

## Limits

- **The saving is paperwork, not medicine.** In the simulation no 2 to 8 °C product spoils; the worst trip uses 16% of its shelf life. Almost all of the money is avoided breach investigations.
- **The alarm finding depends on what you count.** Around the usual alarm, adding ice saves little shelf life, but it still prevents many breaches. Much later it is the other way round.
- **The policy map shows a product that ages very fast** (1.2% of its life per hour). The average simulated trip uses about 0.01% per hour.
- All shipments are simulated. Weather and airports are real, but no real temperature logs were used.
- Costs are assumptions.
- The ageing rate is a standard value, not measured for one medicine. It fits protein medicines poorly.

Most of the code was written with Claude, an AI coding tool. Method and results: [full description](docs/FULL_README.md). Licence: [MIT](LICENSE)
