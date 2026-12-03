import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap

#Hardware
N = 4

qc = QuantumCircuit(N)
qc.cx(0, 1)
qc.cx(0, 3)
qc.cx(1, 3)
qc.cx(0, 2)


cmap = CouplingMap.from_line(N)
pos = {i: (i, 0) for i in range(N)}  
edges = {tuple(sorted(e)) for e in cmap.get_edges()}

def respects_connectivity(circuit, coupling_map):
    allowed = set(coupling_map.get_edges())
    for inst in circuit.data:
        if len(inst.qubits) == 2:
            a = circuit.find_bit(inst.qubits[0]).index
            b = circuit.find_bit(inst.qubits[1]).index
            if (a, b) not in allowed:
                return False
    return True


# Routingv(SABRE)
routed = transpile(
    qc,
    coupling_map=cmap,
    layout_method="trivial",
    routing_method="sabre",
    optimization_level=0,
    seed_transpiler=42,
)

print("=== Original circuit ===")
print(qc.draw("text"))
print("Depth:", qc.depth(), "| Gates:", dict(qc.count_ops()))
print("Valid on hardware?", respects_connectivity(qc, cmap))

print("\n=== Routed circuit (SABRE) ===")
print(routed.draw("text"))
print("Depth:", routed.depth(), "| Gates:", dict(routed.count_ops()))
print("SWAPs inserted:", routed.count_ops().get("swap", 0))
print("Valid on hardware?", respects_connectivity(routed, cmap))


#Visualizing
mapping = {p: p for p in range(N)}
steps = [("start", [], dict(mapping))]

for inst in routed.data:
    name = inst.operation.name
    if name in ("barrier", "measure"):
        continue
    phys = [routed.find_bit(q).index for q in inst.qubits]
    if name == "swap":
        a, b = phys
        mapping[a], mapping[b] = mapping[b], mapping[a]
    steps.append((name, phys, dict(mapping)))

print("\n=== Step-by-step trace ===")
for i, (name, phys, m) in enumerate(steps):
    if name == "start":
        print(f"Step {i}: initial mapping {m}")
    elif name == "swap":
        print(f"Step {i}: SWAP on P{phys[0]}-P{phys[1]} -> mapping {m}")
    else:
        logical = [m[p] for p in phys]
        print(f"Step {i}: {name.upper()} on logical {logical} (physical {phys})")

fig, ax = plt.subplots(figsize=(7, 3))
state = {"i": 0, "playing": True}


def draw(i):
    name, phys, m = steps[i]
    ax.clear()

    # hardware links
    for a, b in edges:
        ax.plot(
            [pos[a][0], pos[b][0]],
            [pos[a][1], pos[b][1]],
            color="lightgray",
            lw=3,
            zorder=1,
        )

    if len(phys) == 2:
        color = "red" if name == "swap" else "green"
        (x0, y0), (x1, y1) = pos[phys[0]], pos[phys[1]]
        ax.plot([x0, x1], [y0, y1], color=color, lw=6, zorder=2)

    for p, (x, y) in pos.items():
        ax.scatter(x, y, s=1100, color="white", edgecolor="black", zorder=3)
        ax.text(x, y, f"q{m[p]}", ha="center", va="center", fontsize=14, zorder=4)
        ax.text(x, y - 0.3, f"P{p}", ha="center", fontsize=10, color="gray")

    if name == "start":
        title = "Initial mapping"
    else:
        title = f"Step {i}/{len(steps) - 1}: {name.upper()} on P{phys}"
    ax.set_title(title)
    ax.set_xlim(-0.6, N - 0.4)
    ax.set_ylim(-0.6, 0.6)
    ax.axis("off")
    fig.canvas.draw_idle()


def tick(_):
    if state["playing"]:
        state["i"] = (state["i"] + 1) % len(steps)
        draw(state["i"])


def on_key(event):
    if event.key == " ":
        state["playing"] = not state["playing"]
    elif event.key == "right":
        state["playing"] = False
        state["i"] = min(state["i"] + 1, len(steps) - 1)
        draw(state["i"])
    elif event.key == "left":
        state["playing"] = False
        state["i"] = max(state["i"] - 1, 0)
        draw(state["i"])


fig.canvas.mpl_connect("key_press_event", on_key)
draw(0)
anim = FuncAnimation(fig, tick, interval=1200, cache_frame_data=False)
plt.show()
