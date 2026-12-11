"""Topologias além da toroidal: grade finita, grafo arbitrário e hipercubo."""

from quantumwalksimulation.topologies.grade import GridWalk, GridWalkSimulation
from quantumwalksimulation.topologies.grafo import GraphWalk, GraphWalkSimulation
from quantumwalksimulation.topologies.hipercubo import HypercubeWalk, HypercubeWalkSimulation

__all__ = [
    "GridWalkSimulation",
    "GridWalk",
    "GraphWalkSimulation",
    "GraphWalk",
    "HypercubeWalkSimulation",
    "HypercubeWalk",
]
