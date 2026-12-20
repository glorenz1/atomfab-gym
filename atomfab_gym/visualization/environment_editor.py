"""Interactive site selection for StructureDesign."""

from html import escape
from pathlib import Path

from atomfab_gym.environments.lattice import Lattice
from .report_html import lattice_projection


class StructureDesigner:
    """Paint and export a substitutional design from a notebook."""

    def _click(self, trace, points, state):
        if points.point_inds:
            self.select(int(trace.customdata[points.point_inds[0]]))

    def button(self, label, fn):
        import ipywidgets as w
        b = w.Button(description=label, layout=w.Layout(width="auto"))

        def click(_):
            try:
                fn()
            except (ValueError, RuntimeError, OverflowError, OSError) as exc:
                self.status.value = escape(str(exc))

        b.on_click(click)
        return b

    def __init__(self, design=None, settings=None, directory="runs"):
        import ipywidgets as w
        import plotly.graph_objects as go
        from atomfab_gym.environments.design import RunSettings, StructureDesign
        self.name = w.Text(description="Name")
        self.nx = w.IntText(description="Cells x")
        self.ny = w.IntText(description="Cells y")
        self.layer = w.ToggleButtons(options=("Target Si", "Initial Si", "Protected", "Sensitive"))
        self.displacement = w.IntText(description="Start hops")
        self.actions = w.IntText(description="Actions")
        self.exposure = w.IntText(description="Exposure")
        self.scenario = w.Dropdown(description="Site rates", options=("fabrication", "stochastic"))
        self.seed = w.IntText(value=17, description="Preview seed")
        self.path = w.Text(value=str(Path(directory) / "structure.json"), description="JSON path")
        self.status = w.HTML()
        self.figure = go.Figure([go.Scatter(mode="lines", hoverinfo="skip", line=dict(color="#afbdc1", width=1)),
                                       go.Scatter(mode="markers"), go.Scatter(mode="markers")])
        self.figure.update_layout(height=380, margin=dict(l=12, r=12, t=8, b=12), showlegend=False,
                                  clickmode="event", xaxis=dict(visible=False),
                                  yaxis=dict(visible=False, scaleanchor="x"), plot_bgcolor="#f4f7f7")
        self._load(design or StructureDesign("Silicon pair", 4, 3, (12, 13)))
        # A FigureWidget embedded in a VBox sends its constructor snapshot to
        # the browser. Populate the drawing before constructing the live widget.
        self.figure = go.FigureWidget(self.figure)
        for trace in self.figure.data[1:]:
            trace.on_click(self._click)
        settings = settings or RunSettings()
        self.displacement.value, self.actions.value = settings.displacement, settings.actions
        self.exposure.value, self.scenario.value = settings.exposure, settings.scenario
        self.widget = w.VBox([
            self.name, w.HBox([self.nx, self.ny, self.button("Create blank cell", self.blank)]),
            self.layer, self.figure,
            w.HTML("Green rings mark targets. Blue sites contain initial Si. Purple sites are protected and amber sites are sensitive."),
            w.HBox([self.displacement, self.actions, self.exposure]), w.HBox([self.scenario, self.seed]),
            w.HBox([self.button("Generate start", self.generate), self.button("Clear start", self.clear_initial),
                    self.button("Validate", self.validate)]),
            w.HBox([self.path, self.button("Export design", self.save), self.button("Import design", self.load)]),
            self.status,
        ])

    def _load(self, design):
        self.lattice = Lattice(design.nx, design.ny)
        self.nx.value, self.ny.value, self.name.value = design.nx, design.ny, design.name
        self.layers = {"Target Si": set(design.target), "Initial Si": set(design.initial or ()),
                       "Protected": set(design.protected), "Sensitive": set(design.sensitive)}
        self.refresh()

    def blank(self):
        self.lattice = Lattice(self.nx.value, self.ny.value)
        self.layers = {key: set() for key in self.layers}
        self.refresh()

    def select(self, site):
        if site not in self.lattice.ids:
            raise ValueError("Unknown site")
        self.layers[self.layer.value].symmetric_difference_update({site})
        self.refresh()

    def refresh(self):
        lat, layers = self.lattice, self.layers
        xy, bonds = lattice_projection(lat)
        lines = [p for i, j in bonds for p in (xy[i], xy[j], (None, None))]
        target = sorted(layers["Target Si"])
        with self.figure.batch_update():
            edges, sites, rings = self.figure.data
            edges.x, edges.y = zip(*lines)
            sites.x, sites.y = xy.T.tolist()
            sites.customdata = lat.ids.tolist()
            sites.marker = dict(size=12, color=[
                "#21639b" if i in layers["Initial Si"] else "#895995" if i in layers["Protected"]
                else "#df982c" if i in layers["Sensitive"] else "#87999c" for i in lat.ids])
            rings.x, rings.y = xy[target].T.tolist()
            rings.customdata = target
            rings.marker = dict(symbol="circle-open", size=20, color="#1c8052", line=dict(width=2))
            sites.hovertemplate = rings.hovertemplate = "Site %{customdata}<extra></extra>"
        self.status.value = " · ".join(f"{key} {sorted(value)}" for key, value in layers.items())

    def structure(self, *, include_initial=True):
        from atomfab_gym.environments.design import StructureDesign
        if (self.nx.value, self.ny.value) != (self.lattice.nx, self.lattice.ny):
            raise ValueError("Apply the new dimensions with Create blank cell")
        return StructureDesign(self.name.value, self.lattice.nx, self.lattice.ny, self.layers["Target Si"],
                               self.layers["Protected"], self.layers["Sensitive"],
                               self.layers["Initial Si"] if include_initial and self.layers["Initial Si"] else None)

    def settings(self):
        from atomfab_gym.environments.design import RunSettings
        return RunSettings(self.displacement.value, self.actions.value, self.exposure.value, self.scenario.value)

    def generate(self):
        from atomfab_gym.environments.design import episode_target
        start = episode_target(self.structure(include_initial=False), self.settings(), self.seed.value, lattice=self.lattice)
        self.layers["Initial Si"] = set(start.initial)
        self.refresh()

    def clear_initial(self):
        self.layers["Initial Si"].clear()
        self.refresh()

    def validate(self):
        from atomfab_gym.environments.design import episode_target
        from atomfab_gym.environments.lattice import matching_distance
        design = self.structure()
        task = episode_target(design, self.settings(), self.seed.value, manual=design.initial is not None, lattice=self.lattice)
        distance = matching_distance(self.lattice.target_distances(task.editable, task.sites), task.initial)
        self.status.value = f"Graph-reachable in {distance} ideal exchanges. Experimental feasibility is unverified."
        return distance

    def save(self):
        self.validate()
        self.structure().save(self.path.value)
        self.status.value = f"Saved {escape(self.path.value)}"

    def load(self):
        from atomfab_gym.environments.design import StructureDesign
        self._load(StructureDesign.load(self.path.value))
