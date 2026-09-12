import numpy as np

"""
This code schema separates the model into:
- shared SIS logic in SISModel
- role-dependent external force in GroupKextSIS

So, in order to implement:
- degree-dependent pressure
- time-dependent theta(t)
- different theta for doctors vs nurses vs patients

=> only override one method, not the whole simulation.

The base class contains the “physics”, while the subclass defines the “environmental rule”.

Epidemiological interpretation:
- Each node represents an individual and its state is 0 (susceptible) or 1 (infected).
- SIS dynamics assume infected individuals recover at rate mu and susceptible individuals
  can be infected by contact with infected neighbors and by an external pressure term.
- The local term captures within-network transmission; the external term models exposure
  from the wider population or an external reservoir, such as a hospital context.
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
        # Initial condition: a small random seed of infected people is introduced.
        # This represents the fact that the epidemic starts from a few infected cases
        # rather than every node being simultaneously infectious.
        rng = np.random.default_rng(self.seed)
        nodes = list(G.nodes())
        N = len(nodes)

        state = {n: 0 for n in nodes}
        infected_init = rng.choice(nodes, size=max(1, int(self.seed_frac * N)), replace=False)
        for n in infected_init:
            state[n] = 1

        return state

    def local_pressure(self, G, state, node):
        # local_pressure is the within-network transmission pressure.
        # It sums the weighted contribution of infected neighbors, so nodes with many
        # infected contacts are more likely to become infected.
        pressure = 0.0
        for nbr in G.neighbors(node):
            w = G[node][nbr].get("weight", 1.0)
            pressure += w * state[nbr]
        return pressure

    def external_pressure(self, G, state, node):
        # This represents the force of infection coming from outside the local network,
        # e.g. the general population or a hospital reservoir. In the basic model it is
        # constant in time and the same for all nodes, scaled by k_ext and theta.
        return self.k_ext * self.theta

    def infection_probability(self, G, state, node):
        # The total hazard is beta * (local pressure + external pressure).
        # This corresponds to a continuous-time SIS formulation where the infection event
        # probability in a time step dt is given by 1 - exp(-lambda * dt).
        loc = self.local_pressure(G, state, node)
        ext = self.external_pressure(G, state, node)
        # return self.beta * (loc + ext) * self.dt  # linear approximation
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
            # Each run starts from a fresh random seeding of the epidemic, which allows
            # us to average over different initial outbreaks and estimate robust mean trends.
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
                        # In SIS, infected individuals can recover and return to the susceptible state.
                        # The recovery event is a Bernoulli trial with probability mu * dt.
                        if rng.random() < self.mu * self.dt:
                            new_state[n] = 0
                            new_recoveries += 1
                    else:
                        # Susceptible nodes become infected according to the force of infection,
                        # which combines local contact pressure and the external pressure term.
                        p_inf = self.infection_probability(G, state, n)
                        if rng.random() < p_inf:
                            new_state[n] = 1
                            new_infections += 1

                state = new_state

                # Epidemiological observables: prevalence is the fraction currently infected,
                # while incidence and recovery quantify the newly infected and newly recovered
                # individuals per time step.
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


class TemporalSISModel(SISModel):
    """SIS model on a temporal contact network.

    The contact list is a DataFrame whose first column gives the time stamp of each contact.
    For each time step, only the contacts active in the corresponding time window are kept in
    the active graph used by the epidemic dynamics. This allows contacts to appear and disappear
    during the simulation, as in a temporal network.
    """

    def __init__(self, beta=0.25, mu=0.08, T=250, theta=0.05, k_ext=1.0,
                 seed_frac=0.10, seed=None, time_col='time', i_col='id-i', j_col='id-j',
                 dt=None):
        super().__init__(beta=beta, mu=mu, T=T, theta=theta, k_ext=k_ext,
                         seed_frac=seed_frac, seed=seed)
        self.time_col = time_col
        self.i_col = i_col
        self.j_col = j_col
        self.dt = dt if dt is not None else 1.0

    def active_graph(self, df, t):
        if self.time_col not in df.columns:
            raise ValueError(f"Column '{self.time_col}' not found in the dataframe.")
        if self.i_col not in df.columns or self.j_col not in df.columns:
            raise ValueError(f"Need columns '{self.i_col}' and '{self.j_col}' in the dataframe.")

        nodes = set(df[self.i_col]).union(set(df[self.j_col]))
        G = __import__('networkx').Graph()
        G.add_nodes_from(nodes)

        if df.empty:
            return G

        t0 = float(t)
        t1 = t0 + self.dt
        mask = (df[self.time_col] >= t0) & (df[self.time_col] < t1)
        active = df.loc[mask, [self.i_col, self.j_col]].copy()

        if active.empty:
            return G

        edges = active.groupby([self.i_col, self.j_col]).size().reset_index(name='weight')
        for _, row in edges.iterrows():
            G.add_edge(int(row[self.i_col]), int(row[self.j_col]), weight=float(row['weight']))

        return G

    def simulate_temporal(self, df, time_points=None, iterations=1):
        if time_points is None:
            if self.time_col not in df.columns:
                raise ValueError(f"Column '{self.time_col}' not found in the dataframe.")
            time_points = np.sort(df[self.time_col].unique())

        if len(time_points) == 0:
            raise ValueError('No time points available in the dataframe.')

        if len(time_points) > 1:
            self.dt = float(np.median(np.diff(np.asarray(time_points))))

        time_points = np.asarray(time_points, dtype=float)
        nodes = sorted(set(df[self.i_col]).union(set(df[self.j_col])))
        N = len(nodes)

        prevalence_runs = []
        incidence_runs = []
        recovery_runs = []

        for _ in range(iterations):
            state = {n: 0 for n in nodes}
            rng = np.random.default_rng(self.seed)
            infected_init = rng.choice(nodes, size=max(1, int(self.seed_frac * N)), replace=False)
            for n in infected_init:
                state[n] = 1

            prevalence_traj = []
            incidence_traj = []
            recovery_traj = []

            for t in time_points:
                G_active = self.active_graph(df, t)
                new_state = state.copy()
                new_infections = 0
                new_recoveries = 0

                for n in nodes:
                    if state[n] == 1:
                        if rng.random() < self.mu * self.dt:
                            new_state[n] = 0
                            new_recoveries += 1
                    else:
                        p_inf = self.infection_probability(G_active, state, n)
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

        return (
            time_points,
            prev_arr.mean(axis=0),
            prev_arr.std(axis=0),
            inc_arr.mean(axis=0),
            inc_arr.std(axis=0),
            rec_arr.mean(axis=0),
            rec_arr.std(axis=0),
        )


class GroupKextSIS(SISModel):
    # This subclass keeps the same SIS transmission logic as the base model, but changes
    # the environmental pressure depending on the individual's group.
    # In a hospital context, patients and staff are not equally exposed to the external reservoir.
    def __init__(self, k_ext_by_group=None, **kwargs):
        super().__init__(**kwargs)
        self.k_ext_by_group = k_ext_by_group or {
            "patient": 1.0,
            "staff": 1.0
        }

    def external_pressure(self, G, state, node):
        # The external force is now modulated by the node's role: for example, staff may be
        # exposed through community contacts, while patients may be more exposed in a ward.
        group = G.nodes[node].get("group", "patient")
        return self.k_ext_by_group.get(group, 1.0) * self.theta


class StatusKextSIS:
    """
    SIS model on a weighted graph with status-dependent external pressure.

    This variant is useful when the epidemic is not only driven by contact structure, but
    also by professional role. In the hospital interpretation, staff and patients experience
    different exposure to the outside world or to specific care environments.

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

        model = StatusKextSIS(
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
        # Map a node to a category that determines its exposure rate.
        # In the epidemiological interpretation, this is the role-dependent external forcing:
        # patient, doctor, nurse, etc. all experience a different theta value.
        status = G.nodes[node].get("status", None)
        group = G.nodes[node].get("group", None)

        if status is not None:
            return str(status).upper()
        if group is not None:
            return str(group).lower()
        return "default"

    def external_pressure(self, G, state, node):
        # For each role, theta represents the amount of infection pressure coming from the
        # broader environment. A patient may have low outside exposure, while a doctor or nurse
        # can have a higher effective contact-driven pressure in a healthcare setting.
        status = self.status_key(G, node)
        theta = self.theta_by_status.get(status, self.theta_default)
        return self.k_ext * theta

    def infection_probability(self, G, state, node):
        # This is the same SIS hazard as before: contagion is driven by infected neighbors and
        # by role-specific exposure to external sources. The probability is computed in a way
        # consistent with a small time-step continuous-time infection process.
        loc = self.local_pressure(G, state, node)
        ext = self.external_pressure(G, state, node)
        return 1.0 - np.exp(-(self.beta * (loc + ext) * self.dt))

    def simulate(self, G):
        # Monte Carlo simulation of the SIS model on a weighted contact network.
        # At each time step, we update all nodes simultaneously from the previous state,
        # which is a standard discrete approximation of the stochastic SIS process.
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
                    # Recovery event: infected node becomes susceptible again.
                    if rng.random() < self.mu * self.dt:
                        new_state[n] = 0
                else:
                    # Infection event: probability is a function of local contact pressure
                    # plus the role-specific external force.
                    p_inf = self.infection_probability(G, state, n)
                    if rng.random() < p_inf:
                        new_state[n] = 1

            state = new_state
            times.append(t * self.dt)
            prevalence.append(sum(state.values()) / N)

        return times, prevalence


def final_prevalence_heatmap(G, beta_values=None, mu_values=None, iterations=20,
                            model_cls=SISModel, **model_kwargs):
    """Return a 2D grid of the mean final prevalence for a beta-mu sweep.

    Parameters
    ----------
    G : networkx.Graph
        Contact network used in the SIS simulation.
    beta_values : array-like, optional
        Infection-rate values to scan along the vertical axis.
    mu_values : array-like, optional
        Recovery-rate values to scan along the horizontal axis.
    iterations : int, optional
        Number of stochastic realizations to average per parameter pair.
    model_cls : type, optional
        SIS model implementation to use. Defaults to SISModel.
    **model_kwargs
        Extra keyword arguments forwarded to the model constructor.

    Returns
    -------
    beta_values : np.ndarray
        The beta values used in the sweep.
    mu_values : np.ndarray
        The mu values used in the sweep.
    heatmap : np.ndarray
        Array of shape (len(beta_values), len(mu_values)) storing the mean final
        prevalence for each parameter pair.
    """
    if beta_values is None:
        beta_values = np.linspace(0.05, 0.50, 10)
    if mu_values is None:
        mu_values = np.linspace(0.02, 0.20, 10)

    beta_values = np.asarray(beta_values, dtype=float)
    mu_values = np.asarray(mu_values, dtype=float)

    heatmap = np.zeros((len(beta_values), len(mu_values)), dtype=float)

    for i, beta in enumerate(beta_values):
        for j, mu in enumerate(mu_values):
            model = model_cls(beta=beta, mu=mu, **model_kwargs)
            _, mean_prevalence, _, _, _, _, _ = model.simulate(G, iterations=iterations)
            heatmap[i, j] = mean_prevalence[-1]

    return beta_values, mu_values, heatmap


def plot_final_prevalence_heatmap(G, beta_values=None, mu_values=None, iterations=20,
                                 model_cls=SISModel, ax=None, cmap='viridis',
                                 **model_kwargs):
    """Plot the final prevalence heat map for all beta-mu pairs."""
    import matplotlib.pyplot as plt

    beta_values, mu_values, heatmap = final_prevalence_heatmap(
        G,
        beta_values=beta_values,
        mu_values=mu_values,
        iterations=iterations,
        model_cls=model_cls,
        **model_kwargs
    )

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))

    image = ax.imshow(
        heatmap,
        origin='lower',
        cmap=cmap,
        aspect='auto',
        extent=[mu_values.min(), mu_values.max(), beta_values.min(), beta_values.max()],
        interpolation='nearest'
    )
    ax.set_xlabel(r'$\mu$')
    ax.set_ylabel(r'$\beta$')
    ax.set_title('Final prevalence heat map')
    cbar = plt.colorbar(image, ax=ax)
    cbar.set_label('Final prevalence')

    return ax, heatmap