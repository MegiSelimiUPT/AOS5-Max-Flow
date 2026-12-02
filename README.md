# AOS5 – Maximum Flow with Column Generation

## Project overview

This project is part of the AOS5 course, Topic C: Column Generation for Path-Flow Maximum Flow.

The objective is to implement and compare two optimization approaches:

- Column generation using a path-flow formulation.
- Compact integer linear programming using an arc-flow formulation.

## Technologies

- Python
- HiGHS (highspy)
- NetworkX
- NumPy
- Pandas
- Matplotlib

## Work distribution

### Column generation
- Path-flow formulation and duality
- Restricted master problem
- Dijkstra pricing problem
- Minimum cut extraction

### Compact ILP and experimental framework
- Arc-flow formulation
- Compact ILP implementation
- Network generation
- NetworkX validation
- Benchmarking and visualization

## Roadmap

- [ ] Study the mathematical formulations
- [ ] Set up the development environment
- [ ] Implement column generation
- [ ] Implement the compact ILP
- [ ] Validate both methods on small networks
- [ ] Integrate both implementations
- [ ] Run scalability experiments
- [ ] Analyze and visualize results
- [ ] Write the final report

## Experimental protocol

Grid sizes: 5×5, 10×10, 20×20, 30×30 and 50×50.

Three instances per size, with identical instances, solver, hardware and a 600-second time limit for both methods.

## Project status

Planning and theoretical study in progress.
