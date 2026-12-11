# Advanced-Air-Mobility-Fleet-Planning

This is a model for the joint deployment of scheduled service and on-demand service in AAM.
This is the baseline (medium demand level, 35 four-seat aircraft) reproducibility package for the course report. The dataset contains: 28 demand scenarios, and pre-calculated 108 daily scheduled plans.

## Files

- `aam_baseline.py`: read data, adjust parameters, solve MIP and export.
- `data/model_data.npz`: baseline numeric inputs, with no pickled Python objects.
- `data/indices.json`: node/route/plan/scenario index order; `data/config.json`: assumptions.
- `data/*.csv`: readable baseline requests, frequencies, aircraft allocations, fares, costs and availability data.

`q_28`, availability arrays, `V_28` and hourly demand have scenario as their first dimension. `plan_f`, `plan_gain`, `plan_B`, `plan_W` and `plan_K` define the menu. `route_*`, `node_kappa`, `E_mask`, `N`, `C`, `m` and `L` define physical/economic inputs. Passenger values in the last half-hour are retained in demand even when no on-demand task can finish by midnight. Scheduled bookings can choose an earlier departure in their booked hour.

## Data and references

Processed demand is constructed from NYC TLC October 2025 high-volume FHV records and taxi-zone data: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page . Potential AAM demand, adoption, party size and closure transfers are study constructs. EWR reverse flows are imputed, not directly observed complete demand. Flight cost uses an assumed multiplier on Joby's historical 2021 investor-disclosure benchmark. Complete sources and modeling limits are in the report.
