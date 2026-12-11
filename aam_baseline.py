from pathlib import Path
import json
import numpy as np
import gurobipy as gp
from gurobipy import GRB


def read_data():
    folder = Path(__file__).resolve().parent / "data"
    ids = json.loads((folder / "indices.json").read_text())
    with np.load(folder / "model_data.npz", allow_pickle=False) as archive:
        d = {name: archive[name].copy() for name in archive.files}
    for name in ["q", "probability", "node_open", "arc_open", "plan_operates",
                 "transfer_bound", "corridor_lambda", "V", "hourly_passenger_demand"]:
        d[name] = d[name + "_28"]
    d["scenario_ids"] = ids["scenario_ids_28"]
    return d, ids


def get_parameters():
    return {
        "fleet_size": 35,
        "passenger_seats": 4,
        "minimum_on_demand_passengers": 1,
        "fare_to_ridehail_multiplier": 1.15,
        "joby_cost_multiplier": 2.0,
        "scheduled_cost_discount": 0.10,
        "manhattan_deployment_fee": 150.0,
        "airport_deployment_fee": 100.0,
        "borrowing_fee": 50.0,
        "closure_probability": 0.10,
    }


def main():
    # ----Read inputs and apply parameters----
    d, ids = read_data()
    p = get_parameters()
    N, C, m = p["fleet_size"], p["passenger_seats"], p["minimum_on_demand_passengers"]
    S, R, L = d["q"].shape
    P, I = d["corridor_endpoint_mask"].shape
    K = len(d["plan_W"])
    d["route_fare"] *= p["fare_to_ridehail_multiplier"] / 1.15
    d["route_cost_O"] *= p["joby_cost_multiplier"] / 2.0
    d["route_cost_E"] *= p["joby_cost_multiplier"] / 2.0
    d["route_cost_F"] = (1 - p["scheduled_cost_discount"]) * d["route_cost_O"]
    d["node_kappa"] = np.array([
        p["manhattan_deployment_fee"] if node in ["JRB", "6N5", "JRA"]
        else p["airport_deployment_fee"] for node in ids["node_ids"]
    ])
    d["plan_K"] = d["plan_B"] @ d["node_kappa"]
    d["corridor_borrowing_eta"] = p["borrowing_fee"] * d["corridor_endpoint_mask"]
    d["probability"] = np.array([
        (1 - p["closure_probability"]) / 7 if sid.endswith("_NORMAL")
        else p["closure_probability"] / 21 for sid in d["scenario_ids"]
    ])
    d["V"] = np.zeros((S, K))
    for k in range(K):
        corridor = d["plan_corridor_index"][k]
        for r in np.flatnonzero(d["route_corridor_index"] == corridor):
            passenger_r = ids["passenger_route_ids"].index(ids["physical_route_ids"][r])
            demand = d["hourly_passenger_demand"][:, passenger_r, :]
            served = np.minimum(C * d["plan_f"][k], demand + d["plan_gain"][k])
            d["V"][:, k] += d["plan_operates"][:, k] * (
                served * d["route_fare"][r] - d["plan_f"][k] * d["route_cost_F"][r]
            ).sum(axis=1)

    # ---- First-stage deployment decisions ----
    model = gp.Model("AAM_baseline")
    model.Params.OutputFlag = 0
    u = model.addVars(K, vtype=GRB.BINARY, name="u")
    z = model.addVars(R, vtype=GRB.BINARY,
                      ub={r: int(d["route_passenger_allowed"][r]) for r in range(R)}, name="z")
    b = model.addVars(I, vtype=GRB.INTEGER, lb=0, ub=N, name="b")
    for corridor in range(P):
        members = np.flatnonzero(d["plan_corridor_index"] == corridor)
        selected = gp.quicksum(u[k] for k in members)
        model.addConstr(selected <= 1, name=f"one_plan[{corridor}]")
        for r in np.flatnonzero(d["route_corridor_index"] == corridor):
            model.addConstr(selected + z[r] <= 1, name=f"mode_exclusive[{r}]")
    model.addConstr(gp.quicksum(d["plan_W"][k] * u[k] for k in range(K)) + b.sum() <= N,
                    name="fleet")
    advance_cost = (gp.quicksum(d["plan_K"][k] * u[k] for k in range(K))
        + gp.quicksum(d["node_kappa"][i] * b[i] for i in range(I))
        + gp.quicksum(d["route_activation_cost"][r] * z[r] for r in range(R)))
    objective = -advance_cost
    x, y, e, v, n = {}, {}, {}, {}, {}

    # ---- Scenarios ----
    for s in range(S):
        outgoing, arrivals = {}, {}
        for i in range(I):
            for t in range(L + 1):
                n[s, i, t] = model.addVar(lb=0, ub=N, vtype=GRB.INTEGER, name=f"s{s}_n[{i},{t}]")
        open_departures = d["E_mask"] & (d["arc_open"][s, :, None] > 0)
        for r, t in zip(*np.nonzero(open_departures)):
            r, t = int(r), int(t)
            key = (s, r, t)
            e[key] = model.addVar(lb=0, ub=N, vtype=GRB.INTEGER, name=f"s{s}_e[{r},{t}]")
            flights = e[key]
            if d["route_passenger_allowed"][r] and d["q"][key] > 0:
                q = int(d["q"][key])
                x[key] = model.addVar(lb=0, ub=N, vtype=GRB.INTEGER, name=f"s{s}_x[{r},{t}]")
                y[key] = model.addVar(lb=0, ub=q, vtype=GRB.INTEGER, name=f"s{s}_y[{r},{t}]")
                model.addConstr(x[key] <= N * z[r], name=f"s{s}_activate[{r},{t}]")
                model.addConstr(m * x[key] <= y[key], name=f"s{s}_minpool[{r},{t}]")
                model.addConstr(y[key] <= C * x[key], name=f"s{s}_seats[{r},{t}]")
                model.addConstr(y[key] <= q * z[r], name=f"s{s}_mode_demand[{r},{t}]")  # vaild inequalties 1
                upper = max(
                    d["route_fare"][r] * min(C * j, q) - d["route_cost_O"][r] * j
                    for j in range(min(N, q // m) + 1)
                )  # vaild inequalties 2
                model.addConstr(d["route_fare"][r] * y[key] - d["route_cost_O"][r] * x[key]
                                <= upper * z[r], name=f"s{s}_integer_profit_bound[{r},{t}]")
                model.addConstr(x[key] + e[key] <= N, name=f"s{s}_arc_bound[{r},{t}]")
                flights += x[key]
            origin = int(d["route_origin_node_index"][r])
            destination = int(d["route_destination_node_index"][r])
            ready = t + int(d["route_tau"][r])
            outgoing.setdefault((origin, t), []).append(flights)
            arrivals.setdefault((destination, ready), []).append(flights)

        for corridor, i in zip(*np.nonzero(d["corridor_lambda"][s])):
            corridor, i = int(corridor), int(i)
            v[s, corridor, i] = model.addVar(lb=0, ub=N, vtype=GRB.INTEGER,
                                            name=f"s{s}_v[{corridor},{i}]")
            members = np.flatnonzero(d["plan_corridor_index"] == corridor)
            model.addConstr(v[s, corridor, i] <= gp.quicksum(
                d["transfer_bound"][s, k, i] * u[k] for k in members
            ), name=f"s{s}_borrow[{corridor},{i}]")
        for i in range(I):
            borrowed = gp.quicksum(v[s, corridor, i] for corridor in range(P) if (s, corridor, i) in v)
            model.addConstr(n[s, i, 0] == b[i] + borrowed, name=f"s{s}_initial[{i}]")
            model.addConstr(n[s, i, L] == b[i] + borrowed, name=f"s{s}_terminal[{i}]")
            for t in range(L):
                departures = gp.quicksum(outgoing.get((i, t), []))
                completed = gp.quicksum(arrivals.get((i, t + 1), []))
                model.addConstr(departures <= n[s, i, t], name=f"s{s}_available[{i},{t}]")
                model.addConstr(n[s, i, t + 1] == n[s, i, t] - departures + completed,
                                name=f"s{s}_balance[{i},{t}]")

        scheduled_value = gp.quicksum(d["V"][s, k] * u[k] for k in range(K))
        response_value = (
            gp.quicksum(d["route_fare"][r] * var for (ss, r, t), var in y.items() if ss == s)
            - gp.quicksum(d["route_cost_O"][r] * var for (ss, r, t), var in x.items() if ss == s)
            - gp.quicksum(d["route_cost_E"][r] * var for (ss, r, t), var in e.items() if ss == s)
            - gp.quicksum(d["corridor_borrowing_eta"][corridor, i] * var
                          for (ss, corridor, i), var in v.items() if ss == s)
        )
        objective += d["probability"][s] * (scheduled_value + response_value)

    # --- Solve the model and print results ----
    model.setObjective(objective, GRB.MAXIMIZE)
    model.Params.Threads = 4
    model.Params.TimeLimit = 300
    model.Params.LogToConsole = 0
    model.optimize()
    if model.SolCount == 0:
        print("No feasible solution found. Solver status:", model.Status)
        model.dispose()
        return

    selected = [k for k in range(K) if u[k].X > 0.5]
    scheduled_aircraft = sum(d["plan_W"][k] for k in selected)
    on_demand_aircraft = sum(b[i].X for i in range(I))
    demand = float(d["probability"] @ d["q"].sum(axis=(1, 2)))
    served = sum(d["probability"][s] * var.X for (s, r, t), var in y.items())
    for k in selected:
        for r in np.flatnonzero(d["route_corridor_index"] == d["plan_corridor_index"][k]):
            passenger_r = ids["passenger_route_ids"].index(ids["physical_route_ids"][r])
            base_served = np.minimum(C * d["plan_f"][k], d["hourly_passenger_demand"][:, passenger_r, :])
            served += float(d["probability"] @ (base_served.sum(axis=1) * d["plan_operates"][:, k]))

    print(f"Expected profit: ${model.ObjVal:,.2f}/day")
    print(f"Scheduled / on-demand / unused aircraft: {scheduled_aircraft:.0f} / {on_demand_aircraft:.0f} / {N - scheduled_aircraft - on_demand_aircraft:.0f}")
    print(f"Baseline service rate: {served / demand if demand else 0:.2%}; unserved: {demand - served:.2f} passengers/day")
    print(f"Solve time: {model.Runtime:.2f} seconds; gap: {model.MIPGap:.6%}; status: {model.Status}")
    print("\nScheduled corridors (peak/off-peak flights per direction/hour):")
    for k in selected:
        corridor = ids["corridor_ids"][d["plan_corridor_index"][k]]
        print(f"  {corridor}: {d['plan_f'][k].max()}/{d['plan_f'][k].min()}, {d['plan_W'][k]} aircraft")
    print("\nOn-demand passenger directions:")
    for r in range(R):
        if z[r].X > 0.5:
            print(" ", ids["physical_route_ids"][r])
    print("\nInitial on-demand deployment:")
    for i in range(I):
        if b[i].X > 0.5:
            print(f"  {ids['node_ids'][i]}: {b[i].X:.0f} aircraft")
    model.dispose()


if __name__ == "__main__":
    main()
