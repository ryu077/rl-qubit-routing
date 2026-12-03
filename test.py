from qiskit import QuantumCircuit
import matplotlib.pyplot as plt

qc = QuantumCircuit(4)

qc.cx(0,1)
qc.cx(0,3)
qc.cx(1,3)
qc.cx(0,2)

fig = qc.draw("mpl")
fig.savefig("circuit.png", dpi=200)
print("Depth :",qc.depth())
print("GateCounts :",dict(qc.count_ops()))
