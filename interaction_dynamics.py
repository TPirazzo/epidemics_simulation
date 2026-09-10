import numpy as np

"""
This code schema separates the model into:
- shared SIS logic in SISModel
- role-dependent external force in GroupThetaSIS

So, in order to implement:
- degree-dependent pressure
- time-dependent theta(t)
- different theta for doctors vs nurses vs patients

=> only override one method, not the whole simulation.

The base class contains the “physics”, while the subclass defines the “environmental rule”.
"""



class SISModel:
    def __init__(self, beta=0.25, mu=0.08, T=250,
                 theta=0.05, k_ext=1.0, seed_frac=0.10, seed=None):
        self.beta = beta
        self.mu = mu
        self.T = T
        self.dt = 1/self.T
        self.theta = theta
        self.k_ext = k_ext
        self.seed_frac = seed_frac
        self.seed = seed

    def initialize_state(self, G):
        rng = np.random.default_rng(self.seed)
        nodes = list(G.nodes())
        N = len(nodes)

        state = {n: 0 for n in nodes}
        infected_init = rng.choice(nodes, size=max(1, int(self.seed_frac * N)), replace=False)
        for n in infected_init:
            state[n] = 1

        return state

    def local_pressure(self, G, state, node):
        pressure = 0.0
        for nbr in G.neighbors(node):
            w = G[node][nbr].get("weight", 1.0)
            pressure += w * state[nbr]
        return pressure

    def external_pressure(self, G, state, node):
        return self.k_ext * self.theta

    def infection_probability(self, G, state, node):
        loc = self.local_pressure(G, state, node)
        ext = self.external_pressure(G, state, node)
        return 1.0 - np.exp(-(self.beta * (loc + ext) * self.dt))

    def simulate(self, G, iterations=1):

        rng = np.random.default_rng(self.seed)
        nodes = list(G.nodes())
        N = len(nodes)
        times = np.arange(self.T)

        prevalence_runs = []
        incidence_runs = []
        recovery_runs = []


        for _ in range(iterations):
            state = self.initialize_state(G)
            prevalence_traj = []
            incidence_traj = []
            recovery_traj = []
            for t in range(self.T):
                new_state = state.copy()
                new_infections = 0
                new_recoveries = 0

                for n in nodes:
                    if state[n] == 1:
                        if rng.random() < self.mu * self.dt:
                            new_state[n] = 0
                            new_recoveries += 1
                    else:
                        p_inf = self.infection_probability(G, state, n)
                        if rng.random() < p_inf:
                            new_state[n] = 1
                            new_infections += 1

                state = new_state

                prevalence_traj.append(sum(state.values()) / N)
                incidence_traj.append(new_infections / N)
                recovery_traj.append(new_recoveries / N)

            prevalence_runs.append(prevalence_traj)
            incidence_runs.append(incidence_traj)
            recovery_runs.append(recovery_traj)

        prev_arr = np.array(prevalence_runs)
        inc_arr = np.array(incidence_runs)
        rec_arr = np.array(recovery_runs)

        mean_prevalence = prev_arr.mean(axis=0)
        std_prevalence = prev_arr.std(axis=0)

        mean_incidence = inc_arr.mean(axis=0)
        std_incidence = inc_arr.std(axis=0)

        mean_recovery = rec_arr.mean(axis=0)
        std_recovery = rec_arr.std(axis=0)

        return times, mean_prevalence, std_prevalence, mean_incidence, std_incidence, mean_recovery, std_recovery

class GroupThetaSIS(SISModel):
    def __init__(self, theta_by_group=None, **kwargs):
        super().__init__(**kwargs)
        self.theta_by_group = theta_by_group or {
            "patient": 0.0,
            "staff": 0.5
        }

    def external_pressure(self, G, state, node):
        group = G.nodes[node].get("group", "patient")
        return self.k_ext * self.theta_by_group.get(group, 0.05)

"""
# example: set groups first
for n in hospital_weighted.nodes():
    hospital_weighted.nodes[n]["group"] = (
        "staff" if hospital_weighted.nodes[n]["status"] in ["NUR", "MED", "ADM"] else "patient"
    )

model = GroupThetaSIS(
    beta=0.25,
    mu=0.08,
    dt=0.1,
    T=250,
    k_ext=1.0,
    theta_by_group={"patient": 0.0, "staff": 0.5},
    seed_frac=0.10,
    seed=42
)

times, prevalence = model.simulate(hospital_weighted)
plt.plot(times, prevalence)
plt.show()
"""

import numpy as np

class StatusThetaSIS:
    """
    SIS model on a weighted graph with status-dependent external pressure.

    The node attribute can be either:
      - "status": e.g. "PAT", "MED", "NUR", "ADM"
      - or "group": e.g. "patient", "staff"

    Example:
        for n in hospital_weighted.nodes():
            hospital_weighted.nodes[n]["status"] = status_map.get(n, "UNK")
            hospital_weighted.nodes[n]["group"] = (
                "staff" if hospital_weighted.nodes[n]["status"] in ["NUR", "MED", "ADM"]
                else "patient"
            )

        model = StatusThetaSIS(
            beta=0.25,
            mu=0.08,
            dt=0.1,
            T=250,
            theta_by_status={"PAT": 0.0, "MED": 0.15, "NUR": 0.15, "ADM": 0.05},
            k_ext=1.0,
            seed_frac=0.10,
            seed=42
        )

        times, prevalence = model.simulate(hospital_weighted)
    """
    def __init__(self, beta=0.25, mu=0.08, dt=0.1, T=250,
                 theta_by_status=None, theta_default=0.05,
                 k_ext=1.0, seed_frac=0.10, seed=None):
        self.beta = beta
        self.mu = mu
        self.dt = dt
        self.T = T
        self.k_ext = k_ext
        self.seed_frac = seed_frac
        self.seed = seed

        self.theta_default = theta_default
        self.theta_by_status = theta_by_status or {
            "PAT": 0.0,
            "MED": 0.10,
            "NUR": 0.10,
            "ADM": 0.05,
            "patient": 0.0,
            "staff": 0.10,
            "doctor": 0.10
        }

    def initialize_state(self, G):
        rng = np.random.default_rng(self.seed)
        nodes = list(G.nodes())
        state = {n: 0 for n in nodes}

        infected_init = rng.choice(
            nodes,
            size=max(1, int(self.seed_frac * len(nodes))),
            replace=False
        )
        for n in infected_init:
            state[n] = 1

        return state

    def local_pressure(self, G, state, node):
        pressure = 0.0
        for nbr in G.neighbors(node):
            w = G[node][nbr].get("weight", 1.0)
            pressure += w * state[nbr]
        return pressure

    def status_key(self, G, node):
        status = G.nodes[node].get("status", None)
        group = G.nodes[node].get("group", None)

        if status is not None:
            return str(status).upper()
        if group is not None:
            return str(group).lower()
        return "default"

    def external_pressure(self, G, state, node):
        status = self.status_key(G, node)
        theta = self.theta_by_status.get(status, self.theta_default)
        return self.k_ext * theta

    def infection_probability(self, G, state, node):
        loc = self.local_pressure(G, state, node)
        ext = self.external_pressure(G, state, node)
        return 1.0 - np.exp(-(self.beta * (loc + ext) * self.dt))

    def simulate(self, G):
        rng = np.random.default_rng(self.seed)
        nodes = list(G.nodes())
        N = len(nodes)
        state = self.initialize_state(G)

        times = []
        prevalence = []

        for t in range(self.T):
            new_state = state.copy()

            for n in nodes:
                if state[n] == 1:
                    if rng.random() < self.mu * self.dt:
                        new_state[n] = 0
                else:
                    p_inf = self.infection_probability(G, state, n)
                    if rng.random() < p_inf:
                        new_state[n] = 1

            state = new_state
            times.append(t * self.dt)
            prevalence.append(sum(state.values()) / N)

        return times, prevalence

"""
for n in hospital_weighted.nodes():
    hospital_weighted.nodes[n]["status"] = status_map.get(n, "UNK")
    hospital_weighted.nodes[n]["group"] = (
        "staff" if hospital_weighted.nodes[n]["status"] in ["NUR", "MED", "ADM"]
        else "patient"
    )

model = StatusThetaSIS(
    beta=0.25,
    mu=0.08,
    dt=0.1,
    T=250,
    theta_by_status={
        "PAT": 0.0,
        "MED": 0.15,
        "NUR": 0.15,
        "ADM": 0.05,
        "patient": 0.0,
        "staff": 0.10
    },
    k_ext=1.0,
    seed_frac=0.10,
    seed=42
)

times, prevalence = model.simulate(hospital_weighted)

plt.plot(times, prevalence)
plt.xlabel("Time")
plt.ylabel("Infected fraction")
plt.title("SIS with status-dependent external pressure")
plt.show()
"""