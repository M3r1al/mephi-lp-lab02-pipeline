"""ЛР 2. Пропускная способность, стоимость подачи и проверка балансов."""
import heapq

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from common import (MIP_OPTIONS, LP_OPTIONS, LABEL, SEED, TOL, ensure, launch, optimal, pyplot, save_csv, save_json)
from report import write_report


def generate():
    rng = np.random.default_rng(SEED)
    arcs = [
        ("S", "A", 56), ("S", "B", 48), ("A", "C", 25), ("A", "D", 21), ("A", "E", 12),
        ("B", "D", 25), ("B", "E", 26), ("C", "F", 18), ("C", "G", 14),
        ("D", "F", 18), ("D", "G", 17), ("D", "H", 14), ("E", "G", 14), ("E", "H", 25),
        ("F", "I", 29), ("G", "I", 17), ("G", "J", 22), ("H", "J", 30),
        ("I", "T", 55), ("J", "T", 54)]
    return {"seed": SEED, "layers": [["S"], ["A", "B"], ["C", "D", "E"], ["F", "G", "H"],
                                      ["I", "J"], ["T"]], "source": "S", "sink": "T",
            "demand_m3_h": 85, "growth_factor": 1.2, "overload_factor": .6,
            "arcs": [{"u": u, "v": v, "capacity": int(cap+rng.integers(-2,3)),
                      "cost": int(rng.integers(1,10))} for u, v, cap in arcs]}


def model(data):
    nodes = [n for layer in data["layers"] for n in layer]
    arcs = data["arcs"]
    # Последняя переменная F вводит предложение источника и отбор в стоке.
    balance = np.zeros((len(nodes), len(arcs)+1))
    for j, a in enumerate(arcs):
        balance[nodes.index(a["u"]), j] = 1
        balance[nodes.index(a["v"]), j] = -1
    balance[nodes.index(data["source"]), -1] = -1
    balance[nodes.index(data["sink"]), -1] = 1
    return balance


def solve(balance, caps, costs, *, target=None, integer=False):
    maximize = target is None
    objective = np.r_[np.zeros(len(caps)) if maximize else costs, -1 if maximize else 0]
    lower = np.zeros(len(caps)+1)
    upper = np.r_[caps, np.inf]
    if not maximize:
        lower[-1] = upper[-1] = target
    if integer:
        return milp(objective, integrality=np.ones(len(objective)),
                    bounds=Bounds(lower, upper), constraints=LinearConstraint(balance, 0, 0),
                    options=MIP_OPTIONS)
    return linprog(objective, A_eq=balance, b_eq=np.zeros(len(balance)),
                   bounds=list(zip(lower, upper)), method="highs-ds", options=LP_OPTIONS)


def run_pair(balance, caps, costs, integer=False):
    maximum = optimal(solve(balance, caps, costs, integer=integer))
    economical = optimal(solve(balance, caps, costs, target=maximum.x[-1], integer=integer))
    return maximum, economical


def verify(data, x, caps, claimed_flow, claimed_cost, integer=False):
    flows = np.asarray(x[:-1])
    nodes = [n for layer in data["layers"] for n in layer]
    signed = {n: 0. for n in nodes}
    for a, volume in zip(data["arcs"], flows):
        signed[a["u"]] += volume
        signed[a["v"]] -= volume
    net = signed.copy()
    net[data["source"]] -= x[-1]
    net[data["sink"]] += x[-1]
    cost = sum(a["cost"]*v for a, v in zip(data["arcs"], flows))
    cap_error = np.maximum(0, np.maximum(-flows, flows-caps))
    errors = [max(abs(v) for v in net.values()), max(cap_error), abs(claimed_flow-x[-1]),
              abs(claimed_cost-cost), max(0, -x[-1])]
    int_error = float(np.max(np.abs(x-np.rint(x))))
    if integer:
        errors.append(int_error)
    ensure(max(errors) <= TOL, "Ошибка независимой проверки сети")
    return {"flow_m3_h": float(signed[data["source"]]), "cost_rub_h": float(cost),
            "balance_errors_by_node": net,
            "bound_errors_by_arc": {f"{a['u']}-{a['v']}": float(e)
                                    for a,e in zip(data["arcs"], cap_error)},
            "objective_flow_error": float(errors[2]), "objective_cost_error": float(errors[3]),
            "max_integer_distance": int_error, "max_error": float(max(errors))}


def greedy(data, capacities):
    """Самый дешёвый доступный путь, без последующей отмены назначенного потока."""
    arcs = data["arcs"]
    f = np.zeros(len(arcs))
    total = 0.
    while True:
        queue = [(0, data["source"], ())]
        seen = set()
        while queue:
            cost, vertex, path = heapq.heappop(queue)
            if vertex in seen:
                continue
            seen.add(vertex)
            if vertex == data["sink"]:
                break
            for i, a in enumerate(arcs):
                if a["u"] == vertex and f[i] < capacities[i]-TOL:
                    heapq.heappush(queue, (cost+a["cost"], a["v"], path+(i,)))
        else:
            return np.r_[f, total]
        delta = min(capacities[i]-f[i] for i in path)
        f[list(path)] += delta
        total += delta


def cut_certificate(data, caps, flows):
    reachable = {data["source"]}
    while True:
        before = len(reachable)
        for a, cap, f in zip(data["arcs"], caps, flows):
            if a["u"] in reachable and cap-f > TOL:
                reachable.add(a["v"])
            if a["v"] in reachable and f > TOL:
                reachable.add(a["u"])
        if len(reachable) == before:
            break
    ids = [i for i,a in enumerate(data["arcs"]) if a["u"] in reachable and a["v"] not in reachable]
    ensure(data["sink"] not in reachable, "В остаточной сети остался увеличивающий путь")
    return sorted(reachable), ids


def draw(data, caps, f, cut_ids, out):
    # Один и тот же порядок слоёв в модели и на схеме.
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(13, 6), layout="constrained")
    positions = {}
    for i, layer in enumerate(data["layers"]):
        ys = {1:[0], 2:[1.1,-1.1], 3:[2,0,-2]}[len(layer)]
        positions.update({n:(i*2.7,y) for n,y in zip(layer,ys)})
    for i, a in enumerate(data["arcs"]):
        p, q = np.array(positions[a["u"]]), np.array(positions[a["v"]])
        color = "#ae4528" if i in cut_ids else "#32657c"
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=color,
                    shrinkA=14, shrinkB=14, linewidth=1.1+1.9*f[i]/max(caps)))
        pos = .61*p + .39*q
        ax.text(*pos, f"{f[i]:.0f}/{caps[i]:.0f}", ha="center", va="center", fontsize=9,
                color=color, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    for n,(x,y) in positions.items():
        ax.scatter(x,y,s=490,c="#1c4051",zorder=4)
        ax.text(x,y,n,color="white",ha="center",va="center",weight="bold",zorder=5)
    ax.set(xlim=(-.5,14), ylim=(-2.65,2.65), title="Базовый поток в трубопроводе")
    ax.text(0,-2.57,"Подписи дуг — поток / ёмкость, м³/ч. Оранжевым выделен минимальный разрез.",
            fontsize=10)
    ax.axis("off")
    fig.savefig(out/"network.png")
    plt.close(fig)


def experiments(data, out):
    arcs = data["arcs"]
    arc_name = lambda i: arcs[i]["u"]+"→"+arcs[i]["v"]
    caps = np.array([a["capacity"] for a in arcs], dtype=float)
    costs = np.array([a["cost"] for a in arcs])
    balance = model(data)
    print("Базовый максимум и минимальная стоимость на максимуме", flush=True)
    primary, secondary = run_pair(balance, caps, costs)
    f = secondary.x[:-1]
    busiest = int(np.argmax(f))
    partial = caps.copy()
    partial[busiest] *= data["overload_factor"]
    closed = caps.copy()
    closed[busiest] = 0
    demand = data["demand_m3_h"]
    cases = [("Базовый", caps, demand), ("Перегрузка", partial, demand),
             ("Рост спроса", caps, demand*data["growth_factor"]), ("Отказ дуги", closed, demand)]
    solutions, scenarios, checks, shadows = [], [], {}, []
    for name, available, requested in cases:
        print(f"Сценарий {name}", flush=True)
        a,b = (primary, secondary) if np.array_equal(available,caps) else run_pair(balance, available, costs)
        contract = solve(balance, available, costs, target=requested)
        ensure(contract.status in (0,2), contract.message)
        served = min(requested, b.x[-1])
        dispatch = contract if contract.success else b
        checks[name] = {"maximum":verify(data,b.x,available,-a.fun,b.fun),
                        "delivery":verify(data,dispatch.x,available,served,dispatch.fun)}
        scenarios.append(dict(scenario=name, arc=arc_name(busiest), capacity=available[busiest],
                              max_status="optimal", max_flow=b.x[-1], demand=requested,
                              contract_status=LABEL[contract.status], served=served,
                              unmet=requested-served, cost_at_max=b.fun, cost_at_served=dispatch.fun))
        for i, arc in enumerate(arcs):
            solutions.append(dict(scenario=name, arc=arc_name(i), capacity=available[i],
                                  max_flow=b.x[i], delivered_flow=dispatch.x[i], cost_per_m3=costs[i]))
    nodes, cut = cut_certificate(data,caps,f)
    ensure(abs(sum(caps[cut])-secondary.x[-1])<=TOL,"Проверка минимального разреза")
    for i in range(len(arcs)):
        marginal = -primary.upper.marginals[i]
        # Конечная разность позволяет отличить локальное узкое место от просто полной трубы.
        if abs(f[i]-caps[i]) <= TOL:
            extra = caps.copy()
            extra[i] += .1
            r = optimal(solve(balance, extra, costs))
            change = -r.fun+primary.fun
            shadows.append(dict(arc=arc_name(i), flow=f[i], capacity=caps[i], in_cut=i in cut,
                                marginal=marginal, delta_capacity=.1, actual_gain=change))
    print("Сравнение с жадной подачей при том же объёме", flush=True)
    g = greedy(data,caps)
    fair = optimal(solve(balance,caps,costs,target=g[-1]))
    checks["Жадный"] = verify(data,g,caps,g[-1],costs@g[:-1])
    checks["Сравнение стоимости"] = verify(data,fair.x,caps,g[-1],fair.fun)
    compare = [dict(method="Жадный", flow=g[-1], cost=costs@g[:-1]),
               dict(method="ЛП при объёме эвристики", flow=fair.x[-1], cost=fair.fun),
               dict(method="ЛП при максимуме", flow=secondary.x[-1], cost=secondary.fun)]
    print("Дополнительное задание: целые единицы подачи", flush=True)
    imax, imin = run_pair(balance,caps,costs,True)
    checks["Целочисленный"] = verify(data,imin.x,caps,-imax.fun,imin.fun,True)
    compare.append(dict(method="MILP при максимуме", flow=imin.x[-1], cost=imin.fun))
    save_csv(out/"comparison.csv", compare)
    save_csv(out/"comparison_flows.csv", [dict(arc=arc_name(i), greedy=g[i], lp_same_volume=fair.x[i],
             lp_max=f[i], integer_max=imin.x[i]) for i in range(len(arcs))])
    save_csv(out/"solution.csv", solutions)
    save_csv(out/"scenarios.csv", scenarios)
    save_csv(out/"bottlenecks.csv", shadows)
    save_json(out/"check.json", checks)
    draw(data,caps,f,cut,out)
    write_report(data,out,scenarios,shadows,compare,nodes,[arc_name(i) for i in cut],checks)


if __name__ == "__main__":
    launch(__file__, generate, experiments)
