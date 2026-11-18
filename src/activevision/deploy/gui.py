"""The ActiveVision desktop application: inspect a part image with the confirmed policy and see every step it took.

A thin Tkinter shell over :class:`activevision.deploy.inspector.Inspector`. Pick a category, open an image (or one of
the bundle's samples), optionally simulate one of the confirmed capture conditions, and inspect. The window shows what
each look saw, the policy's steps and their cost, and whether the decision was made automatically or sent to a person.
Every decision is appended to an audit log beside the bundle. A person's own decision on the part can be recorded
beside it (:mod:`activevision.deploy.reviews`), and a critical part sends every NORMAL to a person.

    activevision gui [--bundle DIR]
    ActiveVision.exe [--bundle DIR] [--self-test OUT.json]
"""

import argparse
import json
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from activevision.deploy import cli

PANEL = 300
COLOURS = {"NORMAL": "#1a7f37", "ANOMALOUS": "#b42318", "REVIEW": "#b54708", "idle": "#57606a"}
HEADLINES = {"NORMAL": "NORMAL", "ANOMALOUS": "ANOMALOUS", "REVIEW": "SEND TO REVIEW"}
CONDITIONS = (("As captured", None), ("Simulate low light", "lowlight"), ("Simulate blur", "blur"))
FILE_TYPES = [("Images", " ".join(f"*{s}" for s in cli.IMAGE_SUFFIXES))]


def truth_of(path):
    """The known label of a bundle sample, from its file name; None for any other image."""
    name = Path(path).name
    return next((label for label in ("normal", "anomalous") if name.startswith(label + "_")), None)


class App:
    def __init__(self, root, bundle_path):
        self.root, self.bundle_path = root, Path(bundle_path)
        self.inspector, self.image, self.photos, self.results = None, None, {}, queue.Queue()
        self.last = None  # the latest single inspection, for recording a person's decision on it
        self.tally = {"inspected": 0, "automated": 0, "review": 0, "known": 0, "correct": 0, "labelled": 0}
        root.title("ActiveVision")
        root.minsize(1180, 640)
        self._build()
        self._busy("Loading the policy and verifying its files…")
        threading.Thread(target=self._load, daemon=True).start()
        root.after(100, self._poll)

    # --- layout ---------------------------------------------------------------------------

    def _build(self):
        root = self.root
        style = ttk.Style(root)
        style.configure("Title.TLabel", font=("Segoe UI", 16, "bold"))
        style.configure("Muted.TLabel", foreground=COLOURS["idle"])
        header = ttk.Frame(root, padding=(14, 10))
        header.pack(fill="x")
        ttk.Label(header, text="ActiveVision", style="Title.TLabel").pack(side="left")
        self.badge = ttk.Label(header, text="", style="Muted.TLabel")
        self.badge.pack(side="left", padx=14)
        ttk.Button(header, text="Evidence…", command=self._evidence).pack(side="right")
        ttk.Separator(root).pack(fill="x")

        body = ttk.Frame(root, padding=12)
        body.pack(fill="both", expand=True)
        controls = ttk.Frame(body, width=250)
        controls.pack(side="left", fill="y", padx=(0, 12))
        ttk.Label(controls, text="Part category").pack(anchor="w")
        self.category = tk.StringVar()
        self.categories = ttk.Combobox(controls, textvariable=self.category, state="readonly", width=30)
        self.categories.pack(fill="x", pady=(2, 10))
        self.categories.bind("<<ComboboxSelected>>", lambda _: self._list_samples())
        ttk.Label(controls, text="Sample images (never used for fitting)").pack(anchor="w")
        self.samples = tk.Listbox(controls, height=6, exportselection=False)
        self.samples.pack(fill="x", pady=(2, 6))
        self.samples.bind("<<ListboxSelect>>", lambda _: self._pick_sample())
        ttk.Button(controls, text="Open image…", command=self._open).pack(fill="x")
        self.chosen = ttk.Label(controls, text="No image chosen", style="Muted.TLabel", wraplength=240)
        self.chosen.pack(anchor="w", pady=(4, 10))
        ttk.Label(controls, text="Capture condition").pack(anchor="w")
        self.condition = tk.StringVar(value="")
        for text, axis in CONDITIONS:
            ttk.Radiobutton(controls, text=text, variable=self.condition, value=axis or "").pack(anchor="w")
        row = ttk.Frame(controls)
        row.pack(anchor="w", pady=(2, 10))
        ttk.Label(row, text="Severity").pack(side="left")
        self.severity = tk.IntVar(value=4)
        ttk.Spinbox(row, from_=3, to=5, textvariable=self.severity, width=4, state="readonly").pack(side="left", padx=6)
        self.critical = tk.BooleanVar(value=False)
        ttk.Checkbutton(controls, text="Critical part: every NORMAL to a person",
                        variable=self.critical).pack(anchor="w", pady=(0, 10))
        self.inspect_button = ttk.Button(controls, text="Inspect", command=self._inspect)
        self.inspect_button.pack(fill="x", ipady=4)
        self.folder_button = ttk.Button(controls, text="Inspect a folder…", command=self._folder)
        self.folder_button.pack(fill="x", pady=(6, 0))

        views = ttk.Frame(body)
        views.pack(side="left", fill="y")
        self.panels = {}
        for column, (key, title) in enumerate((("capture", "Capture, 512 px"), ("first look", "First look, 128 px"),
                                               ("second look", "Second look, 512 px"))):
            ttk.Label(views, text=title).grid(row=0, column=column, sticky="w", padx=4)
            panel = tk.Label(views, width=PANEL, height=PANEL, bg="#eaeef2", image=self._blank())
            panel.grid(row=1, column=column, padx=4, pady=(2, 8))
            self.panels[key] = panel
        self.verdict = tk.Label(views, text="—", font=("Segoe UI", 26, "bold"), fg="white", bg=COLOURS["idle"], pady=10)
        self.verdict.grid(row=2, column=0, columnspan=3, sticky="ew", padx=4)
        self.summary = ttk.Label(views, text="", font=("Segoe UI", 11), wraplength=3 * PANEL)
        self.summary.grid(row=3, column=0, columnspan=3, sticky="w", padx=4, pady=(8, 0))
        person = ttk.Frame(views)
        person.grid(row=4, column=0, columnspan=3, sticky="w", padx=4, pady=(10, 0))
        ttk.Label(person, text="A person checked this part:").pack(side="left")
        self.label_buttons = [ttk.Button(person, text=f"It is {label}", command=lambda v=label: self._label(v))
                              for label in ("normal", "anomalous")]
        for button in self.label_buttons:
            button.pack(side="left", padx=(8, 0))
            button.state(["disabled"])
        self.labelled = ttk.Label(views, text="", style="Muted.TLabel", wraplength=3 * PANEL)
        self.labelled.grid(row=5, column=0, columnspan=3, sticky="w", padx=4, pady=(4, 0))

        trace = ttk.Frame(body)
        trace.pack(side="left", fill="both", expand=True, padx=(12, 0))
        ttk.Label(trace, text="What the policy did").pack(anchor="w")
        self.steps = tk.Text(trace, width=40, wrap="word", state="disabled", font=("Segoe UI", 10), relief="flat",
                             bg="#f6f8fa", padx=8, pady=8)
        self.steps.pack(fill="both", expand=True, pady=(2, 0))

        ttk.Separator(root).pack(fill="x")
        footer = ttk.Frame(root, padding=(14, 6))
        footer.pack(fill="x")
        self.status = ttk.Label(footer, text="", style="Muted.TLabel")
        self.status.pack(side="left")
        self.session = ttk.Label(footer, text="", style="Muted.TLabel", wraplength=760, justify="right")
        self.session.pack(side="right")

    def _blank(self):
        from PIL import Image, ImageTk
        self.photos.setdefault("blank", ImageTk.PhotoImage(Image.new("RGB", (PANEL, PANEL), "#eaeef2")))
        return self.photos["blank"]

    def _show(self, key, array):
        from PIL import Image, ImageTk
        if array is None:
            self.panels[key].configure(image=self._blank())
            return
        image = Image.fromarray(array)  # small views are enlarged without smoothing: these are the pixels the look saw
        image = image.resize((PANEL, PANEL), Image.NEAREST if image.width < PANEL else Image.LANCZOS)
        self.photos[key] = ImageTk.PhotoImage(image)
        self.panels[key].configure(image=self.photos[key])

    # --- background work --------------------------------------------------------------------

    def _busy(self, text):
        self.status.configure(text=text)
        for button in (self.inspect_button, self.folder_button):
            button.state(["disabled"])

    def _ready(self, text):
        self.status.configure(text=text)
        for button in (self.inspect_button, self.folder_button):
            button.state(["!disabled"])

    def _run(self, kind, work):
        def target():
            try:
                self.results.put((kind, work()))
            except Exception as error:  # shown to the user; the window stays usable
                self.results.put(("error", error))
        threading.Thread(target=target, daemon=True).start()

    def _poll(self):
        try:
            while True:
                kind, value = self.results.get_nowait()
                getattr(self, f"_on_{kind}")(value)
        except queue.Empty:
            pass
        finally:  # keep polling even if a handler raised, or the window would stop responding to results
            self.root.after(100, self._poll)

    def _load(self):
        try:
            from activevision.deploy import bundle as bundles
            from activevision.deploy.inspector import Inspector
            inspector = Inspector(bundles.load(self.bundle_path))
            inspector.warm_up()
            self.results.put(("loaded", inspector))
        except Exception as error:
            self.results.put(("fatal", error))

    def _on_fatal(self, error):
        messagebox.showerror("ActiveVision", f"The policy could not be loaded from\n{self.bundle_path}\n\n{error}")
        self.root.destroy()

    def _on_error(self, error):
        text = str(error)
        if "never enlarged" in text:
            text = "The image must be at least 512 px on each side."
        messagebox.showerror("ActiveVision", text)
        self._ready("Ready")

    def _on_loaded(self, inspector):
        self.inspector = inspector
        manifest = inspector.bundle.manifest
        authorization = manifest["authorization"]
        self.audit = inspector.bundle.root.parent / "audit.jsonl"
        from activevision.deploy import reviews
        self.review_log = reviews.default_log(inspector.bundle)
        self.badge.configure(text=f"Policy {manifest['name']} · passed {sum(c['passed'] for c in authorization['checks'])}"
                                  f" of {len(authorization['checks'])} gate checks on {authorization['holdout']['sources']:,}"
                                  f" held-out parts · bundle {inspector.bundle.sha256[:12]} · {inspector.device}")
        self.categories.configure(values=manifest["categories"])
        self.category.set(manifest["categories"][0])
        self._list_samples()
        self._ready("Ready")

    # --- choosing an image ---------------------------------------------------------------------

    def _list_samples(self):
        self.sample_paths = self.inspector.bundle.samples(self.category.get())
        self.samples.delete(0, "end")
        for path in self.sample_paths:
            self.samples.insert("end", path.stem.replace("_", "  "))

    def _pick_sample(self):
        if self.samples.curselection():
            self._choose(self.sample_paths[self.samples.curselection()[0]])

    def _open(self):
        path = filedialog.askopenfilename(title="Open a part image", filetypes=FILE_TYPES)
        if path:
            self.samples.selection_clear(0, "end")
            self._choose(Path(path))

    def _choose(self, path):
        self.image = path
        truth = truth_of(path)
        self.chosen.configure(text=path.name + (f" (known: {truth})" if truth else ""))

    def _simulation(self):
        return (self.condition.get(), self.severity.get()) if self.condition.get() else None

    # --- inspecting ------------------------------------------------------------------------------

    def _inspect(self):
        if self.image is None:
            messagebox.showinfo("ActiveVision", "Choose a sample or open an image first.")
            return
        image, category, simulation, critical = self.image, self.category.get(), self._simulation(), self.critical.get()
        self._busy("Inspecting…")

        def work():
            from activevision.deploy import inspector as runtime
            try:
                capture, digest = runtime.read_capture(image)
            except OSError as error:
                raise ValueError(f"{image.name} could not be read as an image.") from error
            if simulation:
                capture = runtime.simulate(capture, digest, *simulation)
            decision = self.inspector.inspect(capture, category, critical=critical)
            record = runtime.audit_record(self.inspector.bundle, decision, image, digest, cli.simulation_name(simulation))
            runtime.append_jsonl(self.audit, record)
            return decision, truth_of(image), record["category_hint"], (image, digest, cli.simulation_name(simulation))
        self._run("decision", work)

    def _label(self, label):
        """Record a person's decision on the latest inspected part, once per inspection."""
        if self.last is None:
            return
        from activevision.deploy import reviews
        decision, (image, digest, simulated) = self.last
        try:
            made = reviews.record(self.review_log, self.inspector.bundle, decision, image, digest, label,
                                  simulated=simulated)
        except OSError as error:
            messagebox.showerror("ActiveVision", f"The label could not be recorded:\n{error}")
            return
        self.last = None
        for button in self.label_buttons:
            button.state(["disabled"])
        kind = "review case" if made["reason"] == "review" else "check of an automatic decision"
        agreement = "agrees with" if made["agrees"] else "differs from"
        self.labelled.configure(text=f"Recorded as {label} ({kind}; {agreement} the policy)"
                                     + (" · a bundle sample, not new data" if made["bundle_sample"] else ""))
        self.tally["labelled"] += 1
        self._count_text()

    def _on_decision(self, value):
        decision, truth, hint, source = value
        self.last = (decision, source)
        for button in self.label_buttons:
            button.state(["!disabled"])
        self.labelled.configure(text="")
        for key in self.panels:
            self._show(key, decision.views.get(key))
        self.verdict.configure(text=HEADLINES[decision.verdict], bg=COLOURS[decision.verdict])
        lines = [f"The policy calls this part {decision.label} with confidence {decision.confidence:.1%}."]
        if not decision.in_scope:
            lines.append("This capture is unlike anything the policy was measured on, so a person decides.")
        elif decision.steps[-1].startswith("Critical part"):  # the policy decided; the switch sent it on
            lines.append("This is a critical part, so a person checks every NORMAL.")
        elif not decision.automated:
            lines.append("That is below the review threshold, so a person decides.")
        if hint:
            lines.append(f"Check the category: the file is in a folder named {hint}, but {decision.category} is selected.")
        if truth:
            lines.append(f"Known label: {truth}." + (
                " The automatic decision is " + ("correct." if truth == decision.label else "wrong.")
                if decision.automated else ""))
        lines.append(f"Cost {decision.cost_units:.2f} units (1 unit = one 128 px look) · {decision.seconds * 1000:.0f} ms")
        self.summary.configure(text="\n".join(lines))
        self.steps.configure(state="normal")
        self.steps.delete("1.0", "end")
        self.steps.insert("end", "\n\n".join(f"{i}. {step}" for i, step in enumerate(decision.steps, 1)))
        self.steps.configure(state="disabled")
        self._count(decision.automated, decision.label, truth)
        self._ready(f"Ready · decisions are logged to {self.audit.name} beside the bundle")

    def _count(self, automated, label, truth):
        t = self.tally
        t["inspected"] += 1
        t["automated" if automated else "review"] += 1
        if automated and truth:
            t["known"] += 1
            t["correct"] += truth == label
        self._count_text()

    def _count_text(self):
        t = self.tally
        text = f"This session: {t['inspected']} inspected · {t['automated']} automatic · {t['review']} to review"
        if t["known"]:
            text += f" · {t['correct']} of {t['known']} automatic decisions with a known label correct"
        if t["labelled"]:
            text += f" · {t['labelled']} labelled by a person"
        self.session.configure(text=text)

    def _folder(self):
        folder = filedialog.askdirectory(title="Inspect every image in a folder")
        paths = cli.images_in(folder) if folder else []
        if folder and not paths:
            messagebox.showinfo("ActiveVision", "That folder holds no images.")
        if not paths:
            return
        category, simulation, critical = self.category.get(), self._simulation(), self.critical.get()
        self._busy(f"Inspecting {len(paths)} images…")
        self._run("batch", lambda: list(cli.inspect_files(self.inspector, paths, category, simulation, self.audit,
                                                          critical)))

    def _on_batch(self, records):
        for record in records:
            self._count(record["automated"], record["label"], truth_of(record["image"]))
        self._ready(f"Ready · decisions are logged to {self.audit.name} beside the bundle")
        window = tk.Toplevel(self.root)
        window.title(f"{len(records)} images inspected")
        columns = ("image", "verdict", "confidence", "condition", "restoration", "cost_units")
        table = ttk.Treeview(window, columns=columns, show="headings", height=min(20, len(records)))
        for column, width in zip(columns, (260, 100, 90, 90, 150, 80)):
            table.heading(column, text=column.replace("_", " "))
            table.column(column, width=width, anchor="w")
        for record in records:
            table.insert("", "end", values=(Path(record["image"]).name, HEADLINES[record["verdict"]],
                                            f"{record['confidence']:.1%}", record["condition"], record["restoration"],
                                            f"{record['cost_units']:.2f}"))
        table.pack(fill="both", expand=True, padx=10, pady=10)

        def save():
            path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
            if path:
                cli.write_csv(path, records)
        ttk.Button(window, text="Save as CSV…", command=save).pack(pady=(0, 10))

    def _evidence(self):
        if self.inspector is None:
            return
        manifest = self.inspector.bundle.manifest
        authorization, point = manifest["authorization"], manifest["operating_point"]
        window = tk.Toplevel(self.root)
        window.title("Evidence for this policy")
        text = (f"{authorization['status']}\n\nMeasured once on a sealed hold-out of {authorization['holdout']['sources']:,} "
                f"parts ({authorization['holdout']['states']:,} captures) that no design had read.\n"
                f"Decided automatically: {point['automated_coverage']:.1%} of captures, with "
                f"{point['automated_error_rate']:.1%} of those wrong. The rest go to a person.\n"
                f"Accuracy if every capture were decided: {point['accuracy']['policy']:.1%} "
                f"(one look alone: {point['accuracy']['stop']:.1%}).\n\nScope: {authorization['scope']}")
        ttk.Label(window, text=text, wraplength=640, padding=12, justify="left").pack(anchor="w")
        table = ttk.Treeview(window, columns=("check", "measured", "required", "result"), show="headings",
                             height=len(authorization["checks"]))
        for column, width in zip(table["columns"], (300, 110, 110, 80)):
            table.heading(column, text=column)
            table.column(column, width=width, anchor="w")
        for check in authorization["checks"]:
            def shown(v):
                return f"{v:.3f}" if isinstance(v, float) else str(v)
            table.insert("", "end", values=(check["name"].replace("_", " "), shown(check["actual"]),
                                            shown(check["required"]), "pass" if check["passed"] else "FAIL"))
        table.pack(padx=12, pady=(0, 12))


def self_test(bundle_path, out):
    """Without a window: inspect each category's first sample as captured and under both simulated faults."""
    from activevision.deploy import bundle as bundles
    from activevision.deploy.inspector import Inspector
    inspector = Inspector(bundles.load(bundle_path))
    records = []
    for category in inspector.bundle.manifest["categories"]:
        sample = inspector.bundle.samples(category)[:1]
        for simulation in (None, ("lowlight", 4), ("blur", 4)):
            records += list(cli.inspect_files(inspector, sample, category, simulation))
    Path(out).write_text(json.dumps({"bundle_sha256": inspector.bundle.sha256, "device": inspector.device,
                                     "decisions": records}, indent=1), encoding="utf-8")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ActiveVision", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, default=cli.default_bundle())
    parser.add_argument("--self-test", type=Path, metavar="OUT.json", help="inspect the samples without a window")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test(args.bundle, args.self_test)
    if sys.platform == "win32":
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on scaled displays
        except OSError:
            pass
    root = tk.Tk()
    App(root, args.bundle)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
