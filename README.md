# Hospital Epidemic Simulation

This project studies how an infectious disease spreads in a hospital environment using network-based epidemic models. The goal is to model the interaction between a large external population and a smaller hospital community, where transmission can be amplified by close contacts and repeated exposure.

The project combines ideas from epidemic modeling on graphs, especially the SIS framework (Susceptible–Infected–Susceptible), with a community-structured network approach. The broader population acts as an epidemic reservoir, while the hospital network represents a more tightly connected and more vulnerable subpopulation.

## Project idea

The central question is:

> How does infection pressure coming from the general population affect the spread of the same disease inside a hospital ward?

To capture this, the model considers:

- a large heterogeneous network representing the general population,
- a smaller network representing the hospital population,
- links between the two layers that allow the disease to move from the reservoir into the hospital,
- SIS dynamics to model recurrent infection and recovery.

## Model description

The proposed framework is inspired by epidemic spreading on structured networks.

### 1. External reservoir

The general population is represented as a scale-free or heterogeneous network. In this setting, the infection dynamics can be approximated using a degree-based mean-field model:

$$
\frac{d}{dt} \rho_k(t) = -\mu \rho_k(t) + \beta k (1-\rho_k(t)) \Theta(t)
$$

where:

- $\rho_k(t)$ is the fraction of infected nodes of degree $k$,
- $\mu$ is the recovery rate,
- $\beta$ is the transmission rate,
- $\Theta(t)$ is the mean infection pressure from neighboring nodes.

This describes how the disease propagates through a large reservoir of individuals with different connectivity levels.

### 2. Hospital layer

The hospital is modeled as a smaller network with a more local and dense structure, where contacts are stronger and more frequent than in the general population. The dynamics in the hospital can be represented by a local infection term plus an external contribution from the reservoir:

$$
\frac{d\rho_i}{dt} = -\mu \rho_i + \beta(1-\rho_i)\left(\sum_{j \in \partial i^{\text{loc}}} A_{ij}^{\text{loc}} \rho_j + k_i^{\text{ext}} \Theta\right)
$$

where:

- $\rho_i$ is the infection probability of node $i$,
- $A^{\text{loc}}$ is the adjacency matrix of the local hospital network,
- $k_i^{\text{ext}}$ is the number of contacts between node $i$ and the external reservoir,
- $\Theta$ is the average infection prevalence in the reservoir.

This allows us to study how the hospital can be seeded and sustained by infection coming from a larger population.

## Repository structure

- `Net_generator.ipynb` — generation of network structures and graph exploration.
- `SIS_hospital.ipynb` — SIS simulation on a hospital-related contact network.
- `project_presentation/` — LaTeX presentation used to explain the model and results.
- `note.txt` — short project notes and ideas.

## Requirements

The notebooks are intended to run in a Python environment with:

- Python 3
- Jupyter Notebook or JupyterLab
- `networkx`
- `pandas`
- `numpy`
- `matplotlib`

## How to use it

1. Open the notebook in Jupyter.
2. Run the dependency import cells.
3. Build or load the desired network.
4. Tune the epidemic parameters such as:
   - infection rate $\beta$
   - recovery rate $\mu$
   - seeding strategy and initial infected nodes
   - network topology and hospital-external coupling
5. Observe the epidemic prevalence over time and compare different scenarios.

## Suggested analyses

A few useful quantities to study are:

- time evolution of the fraction of infected individuals,
- prevalence in the hospital layer versus the reservoir,
- effect of different initial seed sizes,
- sensitivity to $\beta$, $\mu$, and the number of external links,
- degree heterogeneity and its influence on epidemic thresholds.

## Notes

This repository is primarily exploratory and research-oriented. It is structured around simulation notebooks and conceptual modeling rather than a packaged application. Its purpose is to analyze how network structure and community coupling affect disease propagation in healthcare-related settings.

## References

This work is based on the idea of epidemic spreading on complex networks and on the study of coupled community structures. The main concepts are related to:

- SIS epidemic models on networks,
- scale-free graph models,
- degree-based mean-field approximations,
- networked transmission in heterogeneous populations.

